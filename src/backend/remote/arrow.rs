//! Validate one complete IPC frame at a time. A live job requires explicit
//! Arrow EOS followed by clean HTTP EOF, even at a record batch boundary.
use super::*;
use arrow_ipc::reader::StreamDecoder;
use arrow_schema::TimeUnit;
use bytes::Bytes;
use goose_dataframe::internal::DataType as Phys;
use std::io::{self, Read};

const MAX_FRAME: usize = 64 << 20;
const MAX_METADATA: usize = 16 << 20;

struct Chunks {
    rx: mpsc::Receiver<Bytes>,
    pending: Bytes,
}

impl Read for Chunks {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if self.pending.is_empty() {
            let Some(chunk) = self.rx.blocking_recv() else {
                return Ok(0);
            };
            self.pending = chunk;
        }
        let n = buf.len().min(self.pending.len());
        buf[..n].copy_from_slice(&self.pending.split_to(n));
        Ok(n)
    }
}

// Inspect the lengths before allocating the metadata or passing any bytes to
// Arrow. Only uncompressed schema and record batch messages come from Goose.
fn frame(input: &mut impl Read) -> io::Result<Option<Vec<u8>>> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid Coordinator Arrow frame");
    let mut header = [0; 4];
    input.read_exact(&mut header)?;
    let mut bytes = header.to_vec();
    if header == [0xff; 4] {
        input.read_exact(&mut header)?;
        bytes.extend(header);
    }
    let len = u32::from_le_bytes(header) as usize;
    if len == 0 {
        return Ok(None);
    }
    if len > MAX_METADATA {
        return Err(invalid());
    }
    let offset = bytes.len();
    bytes.resize(offset + len, 0);
    input.read_exact(&mut bytes[offset..])?;
    let message = arrow_ipc::root_as_message(&bytes[offset..]).map_err(|_| invalid())?;
    let body = usize::try_from(message.bodyLength()).map_err(|_| invalid())?;
    if body > MAX_FRAME - bytes.len() {
        return Err(invalid());
    }
    if let Some(batch) = message.header_as_record_batch() {
        if batch.compression().is_some() || !(0..=MAX_ROWS as i64).contains(&batch.length()) {
            return Err(invalid());
        }
        // Overlapping descriptors can require separate copies for alignment.
        let mut remaining = MAX_FRAME;
        for buffer in batch.buffers().ok_or_else(invalid)? {
            let size = usize::try_from(buffer.length()).map_err(|_| invalid())?;
            let start = usize::try_from(buffer.offset()).map_err(|_| invalid())?;
            if start.saturating_add(size) > body || size > remaining {
                return Err(invalid());
            }
            remaining -= size;
        }
    } else if message.header_as_schema().is_none() || body != 0 {
        return Err(invalid());
    }
    bytes.reserve_exact(body);
    if input.take(body as u64).read_to_end(&mut bytes)? != body {
        return Err(io::ErrorKind::UnexpectedEof.into());
    }
    Ok(Some(bytes))
}

#[cfg(test)]
pub(super) fn validate(schema: &Schema, expected: &[Phys]) -> Result<(), Status> {
    validate_with_variant_format(schema, expected, false)
}

pub(super) fn validate_with_variant_format(
    schema: &Schema,
    expected: &[Phys],
    variant_bin: bool,
) -> Result<(), Status> {
    let mismatch = || Status::data_loss("unexpected Coordinator Arrow schema");
    if expected.is_empty()
        && schema.fields().len() == 1
        && schema.field(0).name() == "_empty"
        && schema.field(0).data_type() == &ArrowType::Int32
    {
        return Ok(());
    }
    if schema.fields().len() != expected.len() {
        return Err(mismatch());
    }
    for (field, ty) in schema.fields().iter().zip(expected) {
        if matches!(ty, Phys::Variant) {
            let ext_name = field.metadata().get("ARROW:extension:name").map(String::as_str);
            let ext_meta = field.metadata().get("ARROW:extension:metadata").map(String::as_str);
            let ok = if variant_bin {
                matches!(field.data_type(), ArrowType::Binary | ArrowType::LargeBinary)
                    && ext_name == Some("goose.variant_bin")
                    && ext_meta == Some("{\"version\":1}")
            } else {
                field.data_type() == &ArrowType::Utf8 && ext_name == Some("goose.variant_json")
            };
            if !ok {
                return Err(mismatch());
            }
            continue;
        }
        let exact = match ty {
            Phys::Boolean => ArrowType::Boolean,
            Phys::Int8 => ArrowType::Int8,
            Phys::Int16 => ArrowType::Int16,
            Phys::Int32 => ArrowType::Int32,
            Phys::Int64 => ArrowType::Int64,
            Phys::Float32 => ArrowType::Float32,
            Phys::Float64 => ArrowType::Float64,
            Phys::Decimal(p, s) => ArrowType::Decimal128(*p, *s),
            Phys::Utf8 => ArrowType::Utf8,
            Phys::Binary => ArrowType::Binary,
            Phys::Date32 => ArrowType::Date32,
            Phys::TimestampMicros => ArrowType::Timestamp(TimeUnit::Microsecond, Some("UTC".into())),
            _ => return Err(mismatch()),
        };
        let valid_extension = !field.metadata().keys().any(|k| k.starts_with("ARROW:extension:"));
        if field.data_type() != &exact || !valid_extension {
            return Err(mismatch());
        }
    }
    Ok(())
}

pub(super) async fn stream(
    mut response: Response,
    query: Arc<CompiledPlan>,
    tx: mpsc::Sender<Result<RecordBatch, Status>>,
    token: CancellationToken,
) -> Result<Delivery, Status> {
    let (chunks, rx) = mpsc::channel(4);
    let decoder = spawn_blocking(move || {
        let mut source = Chunks { rx, pending: Bytes::new() };
        let mut decoder = StreamDecoder::new();
        let mut decoded_rows: u64 = 0;
        let invalid = || Status::data_loss("invalid Coordinator Arrow stream");
        loop {
            let bytes = match frame(&mut source) {
                Ok(Some(bytes)) => bytes,
                Ok(None) if decoder.schema().is_some() => break,
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                    return Ok(Delivery::Interrupted(Status::data_loss(
                        "incomplete Coordinator Arrow stream",
                    )));
                }
                _ => return Err(invalid()),
            };
            let Some(batch) = decoder.decode(&mut bytes.into()).map_err(|_| invalid())? else {
                let schema = decoder.schema().ok_or_else(invalid)?;
                let variant_bin = query.envelope.options.variant_wire_format
                    == Some(goose_plan::PlanVariantWireFormat::Binary);
                validate_with_variant_format(&schema, &query.physical, variant_bin)?;
                continue;
            };
            decoded_rows = decoded_rows.checked_add(batch.num_rows() as u64).ok_or_else(invalid)?;
            tokio::runtime::Handle::current().block_on(async {
                tokio::select! {
                    biased;
                    _ = token.cancelled() => Err(Status::cancelled("read cancelled")),
                    result = tx.send(Ok(batch)) => result.map_err(|_| Status::cancelled("client disconnected")),
                }
            })?;
        }
        if !source.pending.is_empty() || source.rx.blocking_recv().is_some() {
            return Err(Status::data_loss("unexpected bytes after Arrow EOS"));
        }
        Ok(Delivery::Complete(decoded_rows, decoder.schema().ok_or_else(invalid)?))
    });
    let http = loop {
        tokio::select! {
            // A rejected schema must also drop a stalled HTTP response.
            _ = chunks.closed() => break Ok(()),
            item = response.chunk() => match item {
                Ok(Some(chunk)) => {
                    if !chunk.is_empty() && chunks.send(chunk).await.is_err() {
                        // The decoder's terminal error takes precedence.
                        break Ok(());
                    }
                }
                Ok(None) => break Ok(()),
                Err(error) => break Err(transport(error)),
            }
        }
    };
    drop(chunks);
    drop(response);
    let delivery = decoder.await.map_err(|_| Status::data_loss("Coordinator IPC decoder failed"))??;
    Ok(match http {
        Ok(()) => delivery,
        Err(status) => Delivery::Interrupted(status),
    })
}
