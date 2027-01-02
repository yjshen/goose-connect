//! Spark Connect 4.3 error identity. No engine error string is a Spark condition.
use prost::Message;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use tonic::{Code, Status};

#[derive(Clone, PartialEq, Message)]
struct RpcStatus {
    #[prost(int32, tag = "1")]
    code: i32,
    #[prost(string, tag = "2")]
    message: String,
    #[prost(message, repeated, tag = "3")]
    details: Vec<prost_types::Any>,
}

#[derive(Clone, PartialEq, Message)]
struct ErrorInfo {
    #[prost(string, tag = "1")]
    reason: String,
    #[prost(string, tag = "2")]
    domain: String,
    #[prost(map = "string, string", tag = "3")]
    metadata: HashMap<String, String>,
}

fn status(code: Code, message: String, info: ErrorInfo) -> Status {
    let inner = RpcStatus {
        code: code as i32,
        message: message.clone(),
        details: vec![prost_types::Any {
            type_url: "type.googleapis.com/google.rpc.ErrorInfo".into(),
            value: info.encode_to_vec(),
        }],
    };
    Status::with_details(code, message, inner.encode_to_vec().into())
}

pub fn unsupported_status(id: &str, msg: impl Into<String>) -> Status {
    status(
        Code::Unimplemented,
        format!("UNIMPLEMENTED [U-{id}]: {}", msg.into()),
        ErrorInfo {
            domain: "goose-connect".into(),
            reason: "UNIMPLEMENTED".into(),
            metadata: HashMap::from([("rejectionId".into(), format!("U-{id}"))]),
        },
    )
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparkExceptionKind {
    Arithmetic,
    PlainArithmetic,
    NumberFormat,
    DateTime,
    ArrayIndexOutOfBounds,
    Analysis,
    PlainAnalysis,
    Parse,
    PlainIllegalArgument,
    SparkIllegalArgument,
    SparkUpgrade,
    Runtime,
    SparkException,
    InvalidPlanInput,
    Internal,
}

impl SparkExceptionKind {
    fn classes(self) -> Vec<&'static str> {
        use SparkExceptionKind::*;
        let mut classes = match self {
            Arithmetic => vec!["org.apache.spark.SparkArithmeticException", "java.lang.ArithmeticException"],
            PlainArithmetic => vec!["java.lang.ArithmeticException"],
            NumberFormat => vec![
                "org.apache.spark.SparkNumberFormatException",
                "java.lang.NumberFormatException",
                "java.lang.IllegalArgumentException",
            ],
            DateTime => vec!["org.apache.spark.SparkDateTimeException", "java.time.DateTimeException"],
            ArrayIndexOutOfBounds => vec![
                "org.apache.spark.SparkArrayIndexOutOfBoundsException",
                "java.lang.ArrayIndexOutOfBoundsException",
                "java.lang.IndexOutOfBoundsException",
            ],
            Analysis => vec![
                "org.apache.spark.sql.catalyst.ExtendedAnalysisException",
                "org.apache.spark.sql.AnalysisException",
            ],
            PlainAnalysis => vec!["org.apache.spark.sql.AnalysisException"],
            Parse => vec![
                "org.apache.spark.sql.catalyst.parser.ParseException",
                "org.apache.spark.sql.AnalysisException",
            ],
            PlainIllegalArgument => vec!["java.lang.IllegalArgumentException"],
            SparkIllegalArgument => {
                vec!["org.apache.spark.SparkIllegalArgumentException", "java.lang.IllegalArgumentException"]
            }
            SparkUpgrade => vec!["org.apache.spark.SparkUpgradeException"],
            Runtime => vec!["org.apache.spark.SparkRuntimeException"],
            SparkException | Internal => vec!["org.apache.spark.SparkException"],
            InvalidPlanInput => vec!["org.apache.spark.sql.connect.common.InvalidPlanInput"],
        };
        if !matches!(self, Analysis | PlainAnalysis | Parse | SparkException | InvalidPlanInput | Internal) {
            classes.push("java.lang.RuntimeException");
        }
        classes.extend(["java.lang.Exception", "java.lang.Throwable", "java.lang.Object"]);
        classes
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn wire_name(self) -> &'static str {
        use SparkExceptionKind::*;
        match self {
            Arithmetic => "SparkArithmeticException",
            PlainArithmetic => "ArithmeticException",
            NumberFormat => "SparkNumberFormatException",
            DateTime => "SparkDateTimeException",
            ArrayIndexOutOfBounds => "SparkArrayIndexOutOfBoundsException",
            Analysis => "ExtendedAnalysisException",
            PlainAnalysis => "AnalysisException",
            Parse => "ParseException",
            PlainIllegalArgument => "IllegalArgumentException",
            SparkIllegalArgument => "SparkIllegalArgumentException",
            SparkUpgrade => "SparkUpgradeException",
            Runtime => "SparkRuntimeException",
            SparkException => "SparkException",
            InvalidPlanInput => "InvalidPlanInput",
            Internal => "SparkException",
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn from_wire_name(name: &str) -> Self {
        use SparkExceptionKind::*;
        let short = name.rsplit('.').next().unwrap_or(name);
        match short {
            "SparkArithmeticException" => Arithmetic,
            "ArithmeticException" | "PlainArithmeticException" => PlainArithmetic,
            "SparkNumberFormatException" | "NumberFormatException" => NumberFormat,
            "SparkDateTimeException" | "DateTimeException" => DateTime,
            "SparkArrayIndexOutOfBoundsException" | "ArrayIndexOutOfBoundsException" => {
                ArrayIndexOutOfBounds
            }
            "ExtendedAnalysisException" => Analysis,
            "AnalysisException" => PlainAnalysis,
            "ParseException" => Parse,
            "IllegalArgumentException" => PlainIllegalArgument,
            "SparkIllegalArgumentException" => SparkIllegalArgument,
            "SparkUpgradeException" => SparkUpgrade,
            "SparkRuntimeException" => Runtime,
            "SparkException" => SparkException,
            "InvalidPlanInput" => InvalidPlanInput,
            _ => Runtime,
        }
    }
}

// Range uses Scala require. ErrorUtils adds Spark metadata only for SparkThrowable.
pub fn zero_range_step() -> Status {
    let classes = SparkExceptionKind::PlainIllegalArgument.classes();
    status(
        Code::Internal,
        "requirement failed: step (0) cannot be 0".into(),
        ErrorInfo {
            reason: classes[0].into(),
            domain: "org.apache.spark".into(),
            metadata: HashMap::from([(
                "classes".into(),
                serde_json::to_string(&classes).expect("class names"),
            )]),
        },
    )
}

pub fn plain_arithmetic_status(msg: impl Into<String>) -> Status {
    let classes = SparkExceptionKind::PlainArithmetic.classes();
    status(
        Code::Internal,
        msg.into(),
        ErrorInfo {
            reason: classes[0].into(),
            domain: "org.apache.spark".into(),
            metadata: HashMap::from([(
                "classes".into(),
                serde_json::to_string(&classes).expect("class names"),
            )]),
        },
    )
}

// Spark tag v4.3.0, common/utils/src/main/resources/error/error-conditions.json.
// SQLSTATE is the subclass override or the parent's state. Cast exceptions also carry
// ansiConfig in ExecutionErrors.scala even though the template omits it.
#[rustfmt::skip]
fn definition(condition: &str) -> Option<(Option<&'static str>, &'static str, &'static [&'static str])> {
    Some(match condition {
        "TABLE_OR_VIEW_NOT_FOUND" => (Some("42P01"), "The table or view <relationName> cannot be found. Verify the spelling and correctness of the schema and catalog.\nSearch path: <searchPath>.\nIf you did not qualify the name with a schema, verify the current_schema() output, or qualify the name with the correct schema and catalog.\nTo tolerate the error on drop use DROP VIEW IF EXISTS or DROP TABLE IF EXISTS.", &["relationName", "searchPath"]),
        "TEMP_TABLE_OR_VIEW_ALREADY_EXISTS" => (Some("42P07"), "Cannot create the temporary view <relationName> because it already exists.\nChoose a different name, drop or replace the existing view.", &["relationName"]),
        "RECURSIVE_VIEW" => (Some("42K0H"), "Recursive view <viewIdent> detected (cycle: <newPath>).", &["viewIdent", "newPath"]),
        "INCOMPATIBLE_VIEW_SCHEMA_CHANGE" => (Some("51024"), "The SQL query of view <viewName> has an incompatible schema change and column <colName> cannot be resolved. Expected <expectedNum> columns named <colName> but got <actualCols>.\nPlease try to re-create the view by running: <suggestion>.", &["viewName", "colName", "expectedNum", "actualCols", "suggestion"]),
        "CANNOT_UP_CAST_DATATYPE" => (Some("42846"), "Cannot up cast <expression> from <sourceType> to <targetType>.\n<details>", &["expression", "sourceType", "targetType", "details"]),
        "INVALID_ESC" => (Some("42604"), "Found an invalid escape string: <invalidEscape>. The escape string must contain only one character.", &["invalidEscape"]),
        "INVALID_ESCAPE_CHAR" => (Some("42604"), "`EscapeChar` should be a string literal of length one, but got <sqlExpr>.", &["sqlExpr"]),
        "CREATE_VIEW_WITH_IF_NOT_EXISTS_AND_REPLACE" => (Some("42601"), "CREATE VIEW <viewName> with both IF NOT EXISTS and REPLACE is not allowed.", &["viewName"]),
        "INVALID_FORMAT.ESC_IN_THE_MIDDLE" => (Some("42601"), "The format is invalid: <format>. The escape character is not allowed to precede <char>.", &["format", "char"]),
        "INVALID_FORMAT.ESC_AT_THE_END" => (Some("42601"), "The format is invalid: <format>. The escape character is not allowed to end with.", &["format"]),
        "INVALID_FORMAT.EMPTY" => (Some("42601"), "The format is invalid: <format>. The number format string cannot be empty.", &["format"]),
        "INVALID_FORMAT.WRONG_NUM_DIGIT" => (Some("42601"), "The format is invalid: <format>. The format string requires at least one number digit.", &["format"]),
        "INVALID_FORMAT.CUR_MUST_BEFORE_DIGIT" => (Some("42601"), "The format is invalid: <format>. Currency characters must appear before digits in the number format.", &["format"]),
        "INVALID_FORMAT.CUR_MUST_BEFORE_DEC" => (Some("42601"), "The format is invalid: <format>. Currency characters must appear before any decimal point in the number format.", &["format"]),
        "INVALID_FORMAT.CONT_THOUSANDS_SEPS" => (Some("42601"), "The format is invalid: <format>. Thousands separators (, or G) must have digits in between them in the number format.", &["format"]),
        "INVALID_FORMAT.THOUSANDS_SEPS_MUST_BEFORE_DEC" => (Some("42601"), "The format is invalid: <format>. Thousands separators (, or G) may not appear after the decimal point in the number format.", &["format"]),
        "INVALID_FORMAT.WRONG_NUM_TOKEN" => (Some("42601"), "The format is invalid: <format>. At most one <token> is allowed in the number format.", &["format", "token"]),
        "INVALID_FORMAT.UNEXPECTED_TOKEN" => (Some("42601"), "The format is invalid: <format>. Found the unexpected <token> in the format string; the structure of the format string must match: `[MI|S]` `[$]` `[0|9|G|,]*` `[.|D]` `[0|9]*` `[$]` `[PR|MI|S]`.", &["format", "token"]),
        "CONVERSION_INVALID_INPUT" => (Some("22018"), "The value <str> (<fmt>) cannot be converted to <targetType> because it is malformed. Correct the value as per the syntax, or change its format. Use <suggestion> to tolerate malformed input and return NULL instead.", &["str", "fmt", "targetType", "suggestion"]),
        "DATATYPE_MISMATCH.INVALID_ARG_VALUE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The <inputName> value must to be a <requireType> literal of <validValues>, but got <inputValue>.", &["sqlExpr", "inputName", "requireType", "validValues", "inputValue"]),
        "INVALID_VECTOR_NORM_DEGREE" => (Some("22023"), "For the <functionName> function, degree must be 1.0, 2.0, or float('inf'), but got <degree>.", &["functionName", "degree"]),
        "VECTOR_DIMENSION_MISMATCH" => (Some("22000"), "Vectors passed to <functionName> must have the same dimension, but got <leftDim> and <rightDim>.", &["functionName", "leftDim", "rightDim"]),
        "INTERVAL_ARITHMETIC_OVERFLOW.WITHOUT_SUGGESTION" => (Some("22015"), "Integer overflow while operating with intervals. Try devising appropriate values for the interval parameters.", &[]),
        "INTERVAL_ARITHMETIC_OVERFLOW.WITH_SUGGESTION" => (Some("22015"), "Integer overflow while operating with intervals. Use <functionName> to tolerate overflow and return NULL instead.", &["functionName"]),
        "INTERVAL_DIVIDED_BY_ZERO" => (Some("22012"), "Division by zero. Use `try_divide` to tolerate divisor being 0 and return NULL instead.", &[]),
        "PATH_NOT_FOUND" => (Some("42K03"), "Path does not exist: <path>.", &["path"]),
        "UNABLE_TO_INFER_SCHEMA" => (Some("42KD9"), "Unable to infer schema for <format>. It must be specified manually.", &["format"]),
        "FAILED_READ_FILE.CANNOT_READ_FILE_FOOTER" => (Some("KD001"), "Encountered error while reading file <path>. Could not read footer. Please ensure that the file is in either ORC or Parquet format. If not, please convert it to a valid format. If the file is in the valid format, please check if it is corrupt. If it is, you can choose to either ignore it or fix the corruption.", &["path"]),
        "FAILED_READ_FILE.FILE_NOT_EXIST" => (Some("KD001"), "Encountered error while reading file <path>. File does not exist. It is possible the underlying files have been updated. You can explicitly invalidate the cache in Spark by running 'REFRESH TABLE tableName' command in SQL or by recreating the Dataset/DataFrame involved.", &["path"]),
        "INTERNAL_ERROR" => (Some("XX000"), "<message>", &["message"]),
        "USER_RAISED_EXCEPTION" => (Some("P0001"), "<errorMessage>", &["errorMessage"]),
        "DIVIDE_BY_ZERO" => (Some("22012"), "Division by zero. Use `try_divide` to tolerate divisor being 0 and return NULL instead. If necessary set <config> to \"false\" to bypass this error.", &["config"]),
        "REMAINDER_BY_ZERO" => (Some("22012"), "Remainder by zero. Use `try_mod` to tolerate divisor being 0 and return NULL instead. If necessary set <config> to \"false\" to bypass this error.", &["config"]),
        "CAST_INVALID_INPUT" => (Some("22018"), "The value <expression> of the type <sourceType> cannot be cast to <targetType> because it is malformed. Correct the value as per the syntax, or change its target type. Use `try_cast` to tolerate malformed input and return NULL instead.", &["expression", "sourceType", "targetType", "ansiConfig"]),
        "CAST_OVERFLOW" => (Some("22003"), "The value <value> of the type <sourceType> cannot be cast to <targetType> due to an overflow. Use `try_cast` to tolerate overflow and return NULL instead.", &["value", "sourceType", "targetType", "ansiConfig"]),
        "ARITHMETIC_OVERFLOW" => (Some("22003"), "<message>.<alternative> If necessary set <config> to \"false\" to bypass this error.", &["message", "alternative", "config"]),
        "BINARY_ARITHMETIC_OVERFLOW" => (Some("22003"), "<value1> <symbol> <value2> caused overflow. Use <functionName> to ignore overflow problem and return NULL.", &["value1", "symbol", "value2", "functionName"]),
        "WRONG_NUM_ARGS.WITHOUT_SUGGESTION" => (Some("42605"), "The <functionName> requires <expectedNum> parameters but the actual number is <actualNum>. Please, refer to '<docroot>' for a fix.", &["functionName", "expectedNum", "actualNum", "docroot"]),
        "WRONG_NUM_ARGS.WITH_SUGGESTION" => (Some("42605"), "The <functionName> requires <expectedNum> parameters but the actual number is <actualNum>. If you have to call this function with <legacyNum> parameters, set the legacy configuration <legacyConfKey> to <legacyConfValue>.", &["functionName", "expectedNum", "actualNum", "legacyNum", "legacyConfKey", "legacyConfValue"]),
        "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION" => (Some("22003"), "<value> cannot be represented as Decimal(<precision>, <scale>). If necessary set <config> to \"false\" to bypass this error, and return NULL instead.", &["value", "precision", "scale", "config"]),
        "NUMERIC_VALUE_OUT_OF_RANGE.WITHOUT_SUGGESTION" => (Some("22003"), " The <roundedValue> rounded half up from <originalValue> cannot be represented as Decimal(<precision>, <scale>).", &["roundedValue", "originalValue", "precision", "scale"]),
        "INVALID_INDEX_OF_ZERO" => (Some("22003"), "The index 0 is invalid. An index shall be either < 0 or > 0 (the first element has index 1).", &[]),
        "INVALID_ARRAY_INDEX" => (Some("22003"), "The index <indexValue> is out of bounds. The array has <arraySize> elements. Use the SQL function `get()` to tolerate accessing element at invalid index and return NULL instead.", &["indexValue", "arraySize"]),
        "INVALID_ARRAY_INDEX_IN_ELEMENT_AT" => (Some("22003"), "The index <indexValue> is out of bounds. The array has <arraySize> elements. Use `try_element_at` to tolerate accessing element at invalid index and return NULL instead.", &["indexValue", "arraySize"]),
        "NULL_MAP_KEY" => (Some("2200E"), "Cannot use null as map key.", &[]),
        "DUPLICATED_MAP_KEY" => (Some("23505"), "Duplicate map key <key> was found, please check the input data. If you want to remove the duplicated keys, you can set <mapKeyDedupPolicy> to \"LAST_WIN\" so that the key inserted at last takes precedence.", &["key", "mapKeyDedupPolicy"]),
        "DATATYPE_MISMATCH.INVALID_MAP_KEY_TYPE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The key of map cannot be/contain <keyType>.", &["sqlExpr", "keyType"]),
        "DATATYPE_MISMATCH.CREATE_NAMED_STRUCT_WITHOUT_FOLDABLE_STRING" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Only foldable `STRING` expressions are allowed to appear at odd position, but they are <inputExprs>.", &["sqlExpr", "inputExprs"]),
        "DATATYPE_MISMATCH.DATA_DIFF_TYPES" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Input to <functionName> should all be the same type, but it's <dataType>.", &["sqlExpr", "functionName", "dataType"]),
        "DATATYPE_MISMATCH.INVALID_ORDERING_TYPE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The <functionName> does not support ordering on type <dataType>.", &["sqlExpr", "functionName", "dataType"]),
        "DATATYPE_MISMATCH.MAP_FUNCTION_DIFF_TYPES" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Input to <functionName> should have been <dataType> followed by a value with same key type, but it's [<leftType>, <rightType>].", &["sqlExpr", "functionName", "dataType", "leftType", "rightType"]),
        "DATATYPE_MISMATCH.ARRAY_FUNCTION_DIFF_TYPES" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Input to <functionName> should have been <dataType> followed by a value with same element type, but it's [<leftType>, <rightType>].", &["sqlExpr", "functionName", "dataType", "leftType", "rightType"]),
        "DATATYPE_MISMATCH.NULL_TYPE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Null typed values cannot be used as arguments of <functionName>.", &["sqlExpr", "functionName"]),
        "COLLECTION_SIZE_LIMIT_EXCEEDED.FUNCTION" => (Some("54000"), "Can't create array with <numberOfElements> elements which exceeding the array size limit <maxRoundedArrayLength>, unsuccessful try to create arrays in the function <functionName>.", &["numberOfElements", "maxRoundedArrayLength", "functionName"]),
        "_LEGACY_ERROR_TEMP_1210" => (None, "The second argument in <funcName> should be a boolean literal.", &["funcName"]),
        "DATATYPE_MISMATCH.CREATE_MAP_KEY_DIFF_TYPES" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The given keys of function <functionName> should all be the same type, but they are <dataType>.", &["sqlExpr", "functionName", "dataType"]),
        "DATATYPE_MISMATCH.CREATE_MAP_VALUE_DIFF_TYPES" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The given values of function <functionName> should all be the same type, but they are <dataType>.", &["sqlExpr", "functionName", "dataType"]),
        "DATATYPE_MISMATCH.UNEXPECTED_NULL" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The <exprName> must not be null.", &["sqlExpr", "exprName"]),
        "DATATYPE_MISMATCH.CAST_WITHOUT_SUGGESTION" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: cannot cast <srcType> to <targetType>.", &["sqlExpr", "srcType", "targetType"]),
        "INVALID_EXTRACT_FIELD_TYPE" => (Some("42000"), "Field name should be a non-null string literal, but it's <extraction>.", &["extraction"]),
        "INCOMPATIBLE_COLUMN_TYPE" => (Some("42825"), "<operator> can only be performed on tables with compatible column types. The <columnOrdinalNumber> column of the <tableOrdinalNumber> table is <dataType1> type which is not compatible with <dataType2> at the same column of the first table.<hint>.", &["operator", "columnOrdinalNumber", "tableOrdinalNumber", "dataType1", "dataType2", "hint"]),
        "FIELD_NOT_FOUND" => (Some("42704"), "No such struct field <fieldName> in <fields>.", &["fieldName", "fields"]),
        "AMBIGUOUS_REFERENCE_TO_FIELDS" => (Some("42000"), "Ambiguous reference to the field <field>. It appears <count> times in the schema.", &["field", "count"]),
        "UNSUPPORTED_FEATURE.SET_OPERATION_ON_MAP_TYPE" => (Some("0A000"), "The feature is not supported: Cannot have MAP type columns in a set operation (INTERSECT, EXCEPT, etc.), but the type of column <colName> is <dataType>.", &["colName", "dataType"]),
        "CANNOT_PARSE_TIME" => (Some("22010"), "The input string <input> cannot be parsed to a TIME value because it does not match to the datetime format <format>.", &["input", "format"]),
        "CANNOT_PARSE_TIMESTAMP" => (Some("22007"), "<message>. Use <func> to tolerate invalid input string and return NULL instead.", &["message", "func"]),
        "DATATYPE_MISMATCH.FILTER_NOT_BOOLEAN" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Filter expression <filter> of type <type> is not a boolean.", &["sqlExpr", "filter", "type"]),
        "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The <paramIndex> parameter requires the <requiredType> type, however <inputSql> has the type <inputType>.", &["sqlExpr", "paramIndex", "requiredType", "inputSql", "inputType"]),
        "SEED_EXPRESSION_IS_UNFOLDABLE" => (Some("42K08"), "The seed expression <seedExpr> of the expression <exprWithSeed> must be foldable.", &["seedExpr", "exprWithSeed"]),
        "DATATYPE_MISMATCH.NON_FOLDABLE_INPUT" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: the input <inputName> should be a foldable <inputType> expression; however, got <inputExpr>.", &["sqlExpr", "inputName", "inputType", "inputExpr"]),
        "DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: the left and right operands of the binary operator have incompatible types (<left> and <right>).", &["sqlExpr", "left", "right"]),
        "DATATYPE_MISMATCH.BINARY_OP_WRONG_TYPE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: the binary operator requires the input type <inputType>, not <actualDataType>.", &["sqlExpr", "inputType", "actualDataType"]),
        "DATATYPE_MISMATCH.CAST_WITH_FUNC_SUGGESTION" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: cannot cast <srcType> to <targetType>. To convert values from <srcType> to <targetType>, you can use the functions <functionNames> instead.", &["sqlExpr", "srcType", "targetType", "functionNames"]),
        "DATATYPE_MISMATCH.CAST_WITH_CONF_SUGGESTION" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: cannot cast <srcType> to <targetType> with ANSI mode on. If you have to cast <srcType> to <targetType>, you can set <config> as <configVal>.", &["sqlExpr", "srcType", "targetType", "config", "configVal"]),
        "SECOND_FUNCTION_ARGUMENT_NOT_INTEGER" => (Some("22023"), "The second argument of <functionName> function needs to be an integer.", &["functionName"]),
        "CANNOT_RESOLVE_DATAFRAME_COLUMN" => (Some("42704"), "Cannot resolve dataframe column <name>. It's probably because of illegal references like `df1.select(df2.col(\"a\"))`.", &["name"]),
        "FAILED_FUNCTION_CALL" => (Some("38000"), "Failed preparing of the function <funcName> for call. Please, double check function's arguments.", &["funcName"]),
        "AMBIGUOUS_REFERENCE" => (Some("42704"), "Reference <name> is ambiguous, could be: <referenceNames>.", &["name", "referenceNames"]),
        "AMBIGUOUS_COLUMN_REFERENCE" => (Some("42702"), "Column <name> is ambiguous. It's because you joined several DataFrame together, and some of these DataFrames are the same.\nThis column points to one of the DataFrames but Spark is unable to figure out which one.\nPlease alias the DataFrames with different names via `DataFrame.alias` before joining them,\nand specify the column using qualified name, e.g. `df.alias(\"a\").join(df.alias(\"b\"), col(\"a.id\") > col(\"b.id\"))`.", &["name"]),
        "JOIN_CONDITION_IS_NOT_BOOLEAN_TYPE" => (Some("42K0E"), "The join condition <joinCondition> has the invalid type <conditionType>, expected \"BOOLEAN\".", &["joinCondition", "conditionType"]),
        "UNRESOLVED_COLUMN.WITH_SUGGESTION" => (Some("42703"), "A column, variable, or function parameter with name <objectName> cannot be resolved. Did you mean one of the following? [<proposal>].", &["objectName", "proposal"]),
        "UNRESOLVED_COLUMN.WITHOUT_SUGGESTION" => (Some("42703"), "A column, variable, or function parameter with name <objectName> cannot be resolved.", &["objectName"]),
        "NUM_COLUMNS_MISMATCH" => (Some("42826"), "<operator> can only be performed on inputs with the same number of columns, but the first input has <firstNumColumns> columns and the <invalidOrdinalNum> input has <invalidNumColumns> columns.", &["operator", "firstNumColumns", "invalidOrdinalNum", "invalidNumColumns"]),
        "UNRESOLVED_COLUMN_AMONG_FIELD_NAMES" => (Some("42703"), "Cannot resolve column name \"<colName>\" among (<fieldNames>).", &["colName", "fieldNames"]),
        "UNRESOLVED_USING_COLUMN_FOR_JOIN" => (Some("42703"), "USING column <colName> cannot be resolved on the <side> side of the join. The <side>-side columns: [<suggestion>].", &["colName", "side", "suggestion"]),
        "INCOMPATIBLE_JOIN_TYPES" => (Some("42613"), "The join types <joinType1> and <joinType2> are incompatible.", &["joinType1", "joinType2"]),
        "COLUMN_ALREADY_EXISTS" => (Some("42711"), "The column <columnName> already exists. Choose another name or rename the existing column.", &["columnName"]),
        "CANNOT_RESOLVE_STAR_EXPAND" => (Some("42704"), "Cannot resolve <targetString>.* given input columns <columns>. Please check that the specified table or struct exists and is accessible in the input columns.", &["targetString", "columns"]),
        "MISSING_GROUP_BY" => (Some("42803"), "The query does not include a GROUP BY clause. Add GROUP BY or turn it into the window functions using OVER clauses.", &[]),
        "MISSING_AGGREGATION" => (Some("42803"), "The non-aggregating expression <expression> is based on columns which are not participating in the GROUP BY clause.\nAdd the columns or the expression to the GROUP BY, aggregate the expression, or use <expressionAnyValue> if you do not care which of the values within a group is returned.", &["expression", "expressionAnyValue"]),
        "GROUP_BY_AGGREGATE" => (Some("42903"), "Aggregate functions are not allowed in GROUP BY, but found <sqlExpr>.", &["sqlExpr"]),
        "GROUP_BY_POS_AGGREGATE" => (Some("42903"), "GROUP BY <index> refers to an expression <aggExpr> that contains an aggregate function. Aggregate functions are not allowed in GROUP BY.", &["index", "aggExpr"]),
        "GROUP_BY_POS_OUT_OF_RANGE" => (Some("42805"), "GROUP BY position <index> is not in select list (valid range is [1, <size>]).", &["index", "size"]),
        "INVALID_AGGREGATE_FILTER.NON_DETERMINISTIC" => (Some("42903"), "The FILTER expression <filterExpr> in an aggregate function is invalid. Expected a deterministic FILTER expression.", &["filterExpr"]),
        "INVALID_AGGREGATE_FILTER.NOT_BOOLEAN" => (Some("42903"), "The FILTER expression <filterExpr> in an aggregate function is invalid. Expected a FILTER expression of the BOOLEAN type.", &["filterExpr"]),
        "NESTED_AGGREGATE_FUNCTION" => (Some("42607"), "It is not allowed to use an aggregate function in the argument of another aggregate function. Please use the inner aggregate function in a sub-query.", &[]),
        "AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION" => (Some("42845"), "Non-deterministic expression <sqlExpr> should not appear in the arguments of an aggregate function.", &["sqlExpr"]),
        "INVALID_WHERE_CONDITION" => (Some("42903"), "The WHERE condition <condition> contains invalid expressions: <expressionList>.\nRewrite the query to avoid window functions, aggregate functions, and generator functions in the WHERE clause.", &["condition", "expressionList"]),
        "INVALID_INLINE_TABLE.FAILED_SQL_EXPRESSION_EVALUATION" => (Some("42000"), "Invalid inline table. Failed to evaluate the SQL expression <sqlExpr>. Please check your syntax and ensure all required tables and columns are available.", &["sqlExpr"]),
        "UNSUPPORTED_EXPR_FOR_OPERATOR" => (Some("42K0E"), "The query operator <operator> contains one or more unsupported expressions.\nConsider to rewrite it to avoid window functions, aggregate functions, and generator functions in the <operator> operator.\nInvalid expressions: [<invalidExprSqls>]", &["operator", "invalidExprSqls"]),
        "ORDER_BY_POS_OUT_OF_RANGE" => (Some("42805"), "ORDER BY position <index> is not in select list (valid range is [1, <size>]).", &["index", "size"]),
        "INVALID_LIMIT_LIKE_EXPRESSION.IS_NEGATIVE" => (Some("42K0E"), "The limit like expression <expr> is invalid. The <name> expression must be equal to or greater than 0, but got <v>.", &["expr", "name", "v"]),
        "SUM_OF_LIMIT_AND_OFFSET_EXCEEDS_MAX_INT" => (Some("22003"), "The sum of the LIMIT clause and the OFFSET clause must not be greater than the maximum 32-bit integer value (2,147,483,647) but found limit = <limit>, offset = <offset>.", &["limit", "offset"]),
        "PARSE_SYNTAX_ERROR" => (Some("42601"), "Syntax error at or near <error><hint>.", &["error", "hint"]),
        "PARSE_EMPTY_STATEMENT" => (Some("42617"), "Syntax error, unexpected empty statement.", &[]),
        "NEGATIVE_SCALE_DISALLOWED" => (Some("0A000"), "Negative scale is not allowed: '<scale>'. Set the config <sqlConf> to \"true\" to allow it.", &["scale", "sqlConf"]),
        "DECIMAL_PRECISION_EXCEEDS_MAX_PRECISION" => (Some("22003"), "Decimal precision <precision> exceeds max precision <maxPrecision>.", &["precision", "maxPrecision"]),
        "UNSUPPORTED_DATATYPE" => (Some("0A000"), "Unsupported data type <typeName>.", &["typeName"]),
        "INVALID_ATTRIBUTE_NAME_SYNTAX" => (Some("42601"), "Syntax error in the attribute name: <name>. Check that backticks appear in pairs, a quoted string is a complete name part and use a backtick only inside quoted name parts.", &["name"]),
        "COLLATION_INVALID_NAME" => (Some("42704"), "The value <collationName> does not represent a correct collation name. Suggested valid collation names: [<proposals>].", &["collationName", "proposals"]),
        "COLLATION_MISMATCH.EXPLICIT" => (Some("42P21"), "Could not determine which collation to use for string functions and operators. Error occurred due to the mismatch between explicit collations: [<explicitTypes>]. Decide on a single explicit collation and remove others.", &["explicitTypes"]),
        "INDETERMINATE_COLLATION_IN_EXPRESSION" => (Some("42P22"), "Data type of <expr> has indeterminate collation. Use COLLATE clause to set the collation explicitly.", &["expr"]),
        "INVALID_INLINE_TABLE.INCOMPATIBLE_TYPES_IN_INLINE_TABLE" => (Some("42000"), "Invalid inline table. Found incompatible types in the column <colName> for inline table.", &["colName"]),
        "UNEXPECTED_INPUT_TYPE" => (Some("42K09"), "Parameter <paramIndex> of function <functionName> requires the <requiredType> type, however <inputSql> has the type <inputType>.", &["paramIndex", "functionName", "requiredType", "inputSql", "inputType"]),
        "UNSUPPORTED_TIME_PRECISION" => (Some("0A001"), "The seconds precision <precision> of the TIME data type is out of the supported range [0, 9].", &["precision"]),
        "UNSUPPORTED_TIME_TYPE" => (Some("0A000"), "The data type TIME is not supported.", &[]),
        "INVALID_TIMESTAMP_PRECISION" => (Some("22023"), "The seconds precision <precision> of <type> is invalid. Expected an integer in [7, 9] for nanosecond precision; use precision 6 or parameterless <type> for the standard microsecond type.", &["precision", "type"]),
        "FEATURE_NOT_ENABLED" => (Some("56038"), "The feature <featureName> is not enabled. Consider setting the config <configKey> to <configValue> to enable this capability.", &["featureName", "configKey", "configValue"]),
        "INVALID_INTERVAL_FORMAT.UNSUPPORTED_FROM_TO_EXPRESSION" => (Some("22006"), "Cannot support (interval '<input>' <from> to <to>) expression.", &["input", "from", "to"]),
        "INVALID_INTERVAL_FORMAT.ARITHMETIC_EXCEPTION" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Uncaught arithmetic exception while parsing '<input>'.", &["input"]),
        "INVALID_INTERVAL_FORMAT.INPUT_IS_EMPTY" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Interval string cannot be empty.", &["input"]),
        "INVALID_INTERVAL_FORMAT.INPUT_IS_NULL" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Interval string cannot be null.", &["input"]),
        "INVALID_INTERVAL_FORMAT.INTERVAL_PARSING" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Error parsing interval <interval> string.", &["input", "interval"]),
        "INVALID_INTERVAL_FORMAT.INVALID_FRACTION" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. <unit> cannot have fractional part.", &["input", "unit"]),
        "INVALID_INTERVAL_FORMAT.INVALID_PRECISION" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Interval can only support nanosecond precision, <value> is out of range.", &["input", "value"]),
        "INVALID_INTERVAL_FORMAT.INVALID_PREFIX" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Invalid interval prefix <prefix>.", &["input", "prefix"]),
        "INVALID_INTERVAL_FORMAT.INVALID_UNIT" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Invalid unit <unit>.", &["input", "unit"]),
        "INVALID_INTERVAL_FORMAT.INVALID_VALUE" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Invalid value <value>.", &["input", "value"]),
        "INVALID_INTERVAL_FORMAT.MISSING_NUMBER" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Expect a number after <word> but hit EOL.", &["input", "word"]),
        "INVALID_INTERVAL_FORMAT.MISSING_UNIT" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Expect a unit name after <word> but hit EOL.", &["input", "word"]),
        "INVALID_INTERVAL_FORMAT.SECOND_NANO_FORMAT" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Interval string does not match second-nano format of ss.nnnnnnnnn.", &["input"]),
        "INVALID_INTERVAL_FORMAT.UNKNOWN_PARSING_ERROR" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Unknown error when parsing <word>.", &["input", "word"]),
        "INVALID_INTERVAL_FORMAT.UNMATCHED_FORMAT_STRING" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Interval string does not match <intervalStr> format of <supportedFormat> when cast to <typeName>: <input>.", &["input", "intervalStr", "supportedFormat", "typeName"]),
        "INVALID_INTERVAL_FORMAT.UNMATCHED_FORMAT_STRING_WITH_NOTICE" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Interval string does not match <intervalStr> format of <supportedFormat> when cast to <typeName>: <input>. Set \"spark.sql.legacy.fromDayTimeString.enabled\" to \"true\" to restore the behavior before Spark 3.0.", &["input", "intervalStr", "supportedFormat", "typeName"]),
        "INVALID_INTERVAL_FORMAT.UNRECOGNIZED_NUMBER" => (Some("22006"), "Error parsing '<input>' to interval. Please ensure that the value provided is in a valid format for defining an interval. You can reference the documentation for the correct format. Unrecognized number <number>.", &["input", "number"]),
        "_LEGACY_ERROR_TEMP_0024" => (None, "Can only have a single from-to unit in the interval literal syntax.", &[]),
        "_LEGACY_ERROR_TEMP_0026" => (None, "Can only use numbers in the interval value part for multiple unit value pairs interval form, but got invalid value: <value>.", &["value"]),
        "_LEGACY_ERROR_TEMP_0027" => (None, "The value of from-to unit must be a string.", &[]),
        "_LEGACY_ERROR_TEMP_0029" => (None, "Cannot mix year-month and day-time fields: <literal>.", &["literal"]),
        "_LEGACY_ERROR_TEMP_0062" => (None, "<msg>.", &["msg"]),
        "_LEGACY_ERROR_TEMP_0063" => (None, "<msg>.", &["msg"]),
        "DUPLICATED_CTE_NAMES" => (Some("42602"), "CTE definition can't have duplicate names: <duplicateNames>.", &["duplicateNames"]),
        "INVALID_LIMIT_LIKE_EXPRESSION.DATA_TYPE" => (Some("42K0E"), "The limit like expression <expr> is invalid. The <name> expression must be integer type, but got <dataType>.", &["expr", "name", "dataType"]),
        "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_INVALID_BOUND" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Window frame upper bound <upper> does not follow the lower bound <lower>.", &["sqlExpr", "upper", "lower"]),
        "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_WRONG_COMPARISON" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The lower bound of a window frame must be <comparison> to the upper bound.", &["sqlExpr", "comparison"]),
        "DATATYPE_MISMATCH.SPECIFIED_WINDOW_FRAME_UNACCEPTED_TYPE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The data type of the <location> bound <exprType> does not match the expected data type <expectedType>.", &["sqlExpr", "location", "exprType", "expectedType"]),
        "DATATYPE_MISMATCH.RANGE_FRAME_WITHOUT_ORDER" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: A range window frame cannot be used in an unordered window specification.", &["sqlExpr"]),
        "UNRESOLVED_ROUTINE" => (Some("42883"), "Cannot resolve routine <routineName> on search path <searchPath>.", &["routineName", "searchPath"]),
        "MISSING_WINDOW_SPECIFICATION" => (Some("42P20"), "Window specification is not defined in the WINDOW clause for <windowName>. For more information about WINDOW clauses, please refer to '<docroot>/sql-ref-syntax-qry-select-window.html'.", &["windowName", "docroot"]),
        "INVALID_NUMERIC_LITERAL_RANGE" => (Some("22003"), "Numeric literal <rawStrippedQualifier> is outside the valid range for <typeName> with minimum value of <minValue> and maximum value of <maxValue>. Please adjust the value accordingly.", &["rawStrippedQualifier", "typeName", "minValue", "maxValue"]),
        "INVALID_EXTRACT_BASE_FIELD_TYPE" => (Some("42000"), "Can't extract a value from <base>. Need a complex type [STRUCT, ARRAY, MAP] but got <other>.", &["base", "other"]),
        "UNCLOSED_BRACKETED_COMMENT" => (Some("42601"), "Found an unclosed bracketed comment. Please, append */ at the end of the comment.", &[]),
        "INVALID_IDENTIFIER" => (Some("42602"), "The unquoted identifier <ident> is invalid and must be back quoted as: `<ident>`. Unquoted identifiers can only contain ASCII letters ('a' - 'z', 'A' - 'Z'), digits ('0' - '9'), and underbar ('_'). Unquoted identifiers must also not start with a digit. Different data sources and meta stores may impose additional restrictions on valid identifiers.", &["ident"]),
        "UNSUPPORTED_TYPED_LITERAL" => (Some("0A000"), "Literals of the type <unsupportedType> are not supported. Supported types are <supportedTypes>.", &["unsupportedType", "supportedTypes"]),
        "INVALID_TYPED_LITERAL" => (Some("42604"), "The value of the typed literal <valueType> is invalid: <value>.", &["valueType", "value"]),
        "SCALAR_SUBQUERY_TOO_MANY_ROWS" => (Some("21000"), "More than one row returned by a subquery used as an expression.", &[]),
        "INVALID_SUBQUERY_EXPRESSION.SCALAR_SUBQUERY_RETURN_MORE_THAN_ONE_OUTPUT_COLUMN" => (Some("42823"), "Scalar subquery must return only one column, but got <number>.", &["number"]),
        "WINDOW_FUNCTION_FRAME_NOT_ORDERED" => (Some("42601"), "Window function <wf_name> requires the window to be ordered. You need to add an ORDER BY clause. For example: SELECT <wf_expr> OVER (PARTITION BY window_partition ORDER BY window_ordering) FROM table.", &["wf_name", "wf_expr"]),
        "WINDOW_FUNCTION_AND_FRAME_MISMATCH" => (Some("42K0E"), "<funcName> function can only be evaluated in an ordered row-based window frame with a single offset: <windowExpr>.", &["funcName", "windowExpr"]),
        "WINDOW_FUNCTION_WITHOUT_OVER_CLAUSE" => (Some("42601"), "Window function <funcName> requires an OVER clause.", &["funcName"]),
        "WINDOW_FUNCTION_NOT_ALLOWED_IN_CLAUSE" => (Some("42601"), "It is not allowed to use window functions inside <clauseName> clause.", &["clauseName"]),
        "UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.UNSUPPORTED_CORRELATED_SCALAR_SUBQUERY" => (Some("0A000"), "Unsupported subquery expression: Correlated scalar subqueries can only be used in filters, aggregations, projections, and UPDATE/MERGE/DELETE commands:\n<treeNode>", &["treeNode"]),
        "INVALID_PARAMETER_VALUE.BIT_POSITION_RANGE" => (Some("22023"), "The value of parameter(s) <parameter> in <functionName> is invalid: expects an integer value in [0, <upper>), but got <invalidValue>.", &["parameter", "functionName", "upper", "invalidValue"]),
        "NON_FOLDABLE_ARGUMENT" => (Some("42K08"), "The function <funcName> requires the parameter <paramName> to be a foldable expression of the type <paramType>, but the actual argument is a non-foldable.", &["funcName", "paramName", "paramType"]),
        "DATATYPE_MISMATCH.INPUT_SIZE_NOT_ONE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Length of <exprName> should be 1.", &["sqlExpr", "exprName"]),
        "DATETIME_FIELD_OUT_OF_BOUNDS.WITHOUT_SUGGESTION" => (Some("22023"), "<rangeMessage>.", &["rangeMessage"]),
        "ILLEGAL_DAY_OF_WEEK" => (Some("22009"), "Illegal input for day of week: <string>.", &["string"]),
        "DATETIME_OVERFLOW" => (Some("22008"), "Datetime operation overflow: <operation>.", &["operation"]),
        "INVALID_FRACTION_OF_SECOND" => (Some("22023"), "The fraction of sec must be zero. Valid range is [0, 60].", &["secAndMicros"]),
        "INVALID_PARAMETER_VALUE.DATETIME_UNIT" => (Some("22023"), "The value of parameter(s) <parameter> in <functionName> is invalid: <invalidValue>.", &["functionName", "invalidValue", "parameter"]),
        "INVALID_PARAMETER_VALUE.TIME_UNIT" => (Some("22023"), "The value of parameter(s) <parameter> in <functionName> is invalid: expects one of the units 'HOUR', 'MINUTE', 'SECOND', 'MILLISECOND', 'MICROSECOND', but got '<invalidValue>'.", &["functionName", "invalidValue", "parameter"]),
        "INVALID_TIME_LITERAL_PRECISION" => (Some("22023"), "The time literal <value> has more than 9 fractional-second digits. The maximum supported fractional-second precision of a time literal is 9 (nanoseconds).", &["value"]),
        "INVALID_TIMEZONE" => (Some("22009"), "The timezone: <timeZone> is invalid. The timezone must be either a region-based zone ID or a zone offset. Region IDs must have the form 'area/city', such as 'America/Los_Angeles'. Zone offsets must be in the format '(+|-)HH', '(+|-)HH:mm’ or '(+|-)HH:mm:ss', e.g '-08' , '+01:00' or '-13:33:33', and must be in the range from -18:00 to +18:00. 'Z' and 'UTC' are accepted as synonyms for '+00:00'.", &["timeZone"]),
        "INVALID_EXTRACT_FIELD" => (Some("42601"), "Cannot extract <field> from <expr>.", &["field", "expr"]),
        "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_PATTERN_RECOGNITION" => (Some("42K0B"), "Fail to recognize <pattern> pattern in the DateTimeFormatter. 1) You can set <config> to \"LEGACY\". 2) See '<docroot>/sql-ref-datetime-pattern.html'.", &["pattern", "config", "docroot"]),
        "INCONSISTENT_BEHAVIOR_CROSS_VERSION.DATETIME_WEEK_BASED_PATTERN" => (Some("42K0B"), "Fail to recognize '<c>' pattern in the DateTimeFormatter.", &["c"]),
        "INVALID_DATETIME_PATTERN.LENGTH" => (Some("22007"), "Too many letters in datetime pattern: <pattern>.", &["pattern"]),
        "INVALID_DATETIME_PATTERN.ILLEGAL_CHARACTER" => (Some("22007"), "Illegal pattern character found in datetime pattern: <c>.", &["c", "pattern"]),
        "INVALID_DATETIME_PATTERN.WITH_SUGGESTION" => (Some("22007"), "Unrecognized datetime pattern: <pattern>. See '<docroot>/sql-ref-datetime-pattern.html'.", &["pattern", "docroot"]),
        "INVALID_PARAMETER_VALUE.REGEX_GROUP_INDEX" => (Some("22023"), "The value of parameter(s) <parameter> in <functionName> is invalid: expects a group index between 0 and <groupCount>, but got <groupIndex>.", &["functionName", "parameter", "groupIndex", "groupCount"]),
        "INVALID_PARAMETER_VALUE.PATTERN" => (Some("22023"), "The value of parameter(s) <parameter> in <functionName> is invalid: <value>.", &["functionName", "parameter", "value"]),
        "INVALID_PARAMETER_VALUE.CHARSET" => (Some("22023"), "The value of parameter(s) <parameter> in <functionName> is invalid: expects one of the <charsets>, but got <charset>.", &["functionName", "parameter", "charsets", "charset"]),
        "INVALID_PARAMETER_VALUE.START" => (Some("22023"), "The value of parameter(s) <parameter> in <functionName> is invalid: Expects a positive or a negative value for `start`, but got 0.", &["parameter", "functionName"]),
        "INVALID_PARAMETER_VALUE.LENGTH" => (Some("22023"), "The value of parameter(s) <parameter> in <functionName> is invalid: Expects `length` greater than or equal to 0, but got <length>.", &["parameter", "length", "functionName"]),
        "INVALID_REGEXP_REPLACE" => (Some("22023"), "Could not perform regexp_replace for source = \"<source>\", pattern = \"<pattern>\", replacement = \"<replacement>\" and position = <position>.", &["source", "pattern", "replacement", "position"]),
        "INVALID_URL" => (Some("22P02"), "The url is invalid: <url>. Use `try_parse_url` to tolerate invalid URL and return NULL instead.", &["url"]),
        "MALFORMED_CHARACTER_CODING" => (Some("22000"), "Invalid value found when performing <function> with <charset>", &["function", "charset"]),
        "QUALIFY_REQUIRES_WINDOW_FUNCTION" => (Some("42903"), "The QUALIFY clause requires at least one window function in the current SELECT list or the QUALIFY condition.", &[]),
        "UNRESOLVED_ALL_IN_GROUP_BY" => (Some("42803"), "Cannot infer grouping columns for GROUP BY ALL based on the select clause. Please explicitly specify the grouping columns.", &[]),
        "DATATYPE_MISMATCH.VALUE_OUT_OF_RANGE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The <exprName> must be in <valueRange>, but got <currentValue>.", &["sqlExpr", "exprName", "valueRange", "currentValue"]),
        "CANNOT_DECODE_URL" => (Some("22546"), "The provided URL cannot be decoded: <url>.", &["url"]),
        "INVALID_SQL_SYNTAX.EMPTY_IN_PREDICATE" => (Some("42000"), "Invalid SQL syntax: IN predicate requires at least one value. Empty IN clauses like 'IN ()' are not allowed. Consider using 'WHERE FALSE' if you need an always-false condition, or provide at least one value in the IN list.", &[]),
        "UNEXPECTED_POSITIONAL_ARGUMENT" => (Some("4274K"), "Cannot invoke routine <routineName> because it contains positional argument(s) following the named argument assigned to <parameterName>; please rearrange them so the positional arguments come first and then retry the query again.", &["routineName", "parameterName"]),
        "DUPLICATE_ROUTINE_PARAMETER_ASSIGNMENT.DOUBLE_NAMED_ARGUMENT_REFERENCE" => (Some("4274K"), "Call to routine <routineName> is invalid because it includes multiple argument assignments to the same parameter name <parameterName>. More than one named argument referred to the same parameter. Please assign a value only once.", &["routineName", "parameterName"]),
        "DUPLICATE_ROUTINE_PARAMETER_ASSIGNMENT.BOTH_POSITIONAL_AND_NAMED" => (Some("4274K"), "Call to routine <routineName> is invalid because it includes multiple argument assignments to the same parameter name <parameterName>. A positional argument and named argument both referred to the same parameter. Please remove the named argument referring to this parameter.", &["routineName", "parameterName"]),
        "REQUIRED_PARAMETER_NOT_FOUND" => (Some("4274K"), "Cannot invoke routine <routineName> because the parameter named <parameterName> is required, but the routine call did not supply a value. Please update the routine call to supply an argument value (either positionally at index <index> or by name) and retry the query again.", &["routineName", "parameterName", "index"]),
        "UNRECOGNIZED_PARAMETER_NAME" => (Some("4274K"), "Cannot invoke routine <routineName> because the routine call included a named argument reference for the argument named <argumentName>, but this routine does not include any signature containing an argument with this name. Did you mean one of the following? [<proposal>].", &["routineName", "argumentName", "proposal"]),
        "NAMED_PARAMETERS_NOT_SUPPORTED" => (Some("4274K"), "Named parameters are not supported for function <functionName>; please retry the query with positional arguments to the function call instead.", &["functionName"]),
        "INVALID_OPTIONS.NON_MAP_FUNCTION" => (Some("42K06"), "Invalid options: Must use the `map()` function for options.", &[]),
        "INVALID_OPTIONS.NON_STRING_TYPE" => (Some("42K06"), "Invalid options: A type of keys and values in `map()` must be string, but got <mapType>.", &["mapType"]),
        "INVALID_SCHEMA.NON_STRING_LITERAL" => (Some("42K07"), "The input schema <inputSchema> is not a valid schema string. The input expression must be string literal and not null.", &["inputSchema"]),
        "CONNECT_INVALID_PLAN.LAMBDA_FUNCTION_ARGUMENT_COUNT_INVALID" => (Some("56K00"), "The Spark Connect plan is invalid. LambdaFunction requires 1 ~ 3 arguments, but got <got> ones!", &["got"]),
        "CONNECT_INVALID_PLAN.UNRESOLVED_NAMED_LAMBDA_VARIABLE_REQUIRES_NAME_PART" => (Some("56K00"), "The Spark Connect plan is invalid. UnresolvedNamedLambdaVariable requires at least one name part!", &[]),
        "CONNECT_INVALID_PLAN.INCOMPATIBLE_LITERAL_DATA_TYPE" => (Some("56K00"), "The Spark Connect plan is invalid. Incompatible data type <dataTypeKindCase> for literal <literalTypeCase>", &["dataTypeKindCase", "literalTypeCase"]),
        "CONNECT_INVALID_PLAN.INVALID_ONE_OF_FIELD_NOT_SET" => (Some("56K00"), "The Spark Connect plan is invalid. This oneOf field in <fullName> is not set: <name>", &["fullName", "name"]),
        "INVALID_LAMBDA_FUNCTION_CALL.NON_HIGHER_ORDER_FUNCTION" => (Some("42K0D"), "Invalid lambda function call. A lambda function should only be used in a higher order function. However, its class is <class>, which is not a higher order function.", &["class"]),
        "INVALID_LAMBDA_FUNCTION_CALL.PARAMETER_DOES_NOT_ACCEPT_LAMBDA_FUNCTION" => (Some("42K0D"), "Invalid lambda function call. You passed a lambda function to a parameter that does not accept it. Please check if lambda function argument is in the correct position.", &[]),
        "INVALID_LAMBDA_FUNCTION_CALL.NUM_ARGS_MISMATCH" => (Some("42K0D"), "Invalid lambda function call. A higher order function expects <expectedNumArgs> arguments, but got <actualNumArgs>.", &["expectedNumArgs", "actualNumArgs"]),
        "INVALID_LAMBDA_FUNCTION_CALL.DUPLICATE_ARG_NAMES" => (Some("42K0D"), "Invalid lambda function call. The lambda function has duplicate arguments <args>. Please, consider to rename the argument names or set <caseSensitiveConfig> to \"true\".", &["args", "caseSensitiveConfig"]),
        "DATATYPE_MISMATCH.UNEXPECTED_RETURN_TYPE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: The <functionName> requires return <expectedType> type, but the actual is <actualType> type.", &["sqlExpr", "functionName", "expectedType", "actualType"]),
        "DATATYPE_MISMATCH.MAP_ZIP_WITH_DIFF_TYPES" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Input to the <functionName> should have been two maps with compatible key types, but it's [<leftType>, <rightType>].", &["sqlExpr", "functionName", "leftType", "rightType"]),
        "UNSUPPORTED_SUBQUERY_EXPRESSION_CATEGORY.HIGHER_ORDER_FUNCTION" => (Some("0A000"), "Unsupported subquery expression: Subquery expressions are not supported within higher-order functions. Please remove all subquery expressions from higher-order functions and then try the query again.", &[]),
        "DATATYPE_MISMATCH.INVALID_JSON_SCHEMA" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Input schema <schema> must be a struct, an array, a map or a variant.", &["sqlExpr", "schema"]),
        "DATATYPE_MISMATCH.INVALID_JSON_MAP_KEY_TYPE" => (Some("42K09"), "Cannot resolve <sqlExpr> due to data type mismatch: Input schema <schema> can only contain STRING as a key type for a MAP.", &["sqlExpr", "schema"]),
        "UNSUPPORTED_CHAR_OR_VARCHAR_AS_STRING" => (Some("0A000"), "The char/varchar type can't be used in the table schema.\nIf you want Spark treat them as string type as same as Spark 3.0 and earlier, please set \"spark.sql.legacy.charVarcharAsString\" to \"true\".", &[]),
        "PARSE_MODE_UNSUPPORTED" => (Some("42601"), "The function <funcName> doesn't support the <mode> mode. Acceptable modes are PERMISSIVE and FAILFAST.", &["funcName", "mode"]),
        "INVALID_CORRUPT_RECORD_TYPE" => (Some("42804"), "The column <columnName> for corrupt records must have the nullable STRING type, but got <actualType>.", &["columnName", "actualType"]),
        "EXPLODE_EMBEDDED_ARRAY_UNSUPPORTED_USAGE" => (Some("0A000"), "The 'explodeEmbeddedArray' option can only be used when reading JSON files. It is not supported in <usage>.", &["usage"]),
        _ => {
            debug_assert!(false, "unregistered Spark condition: {condition}");
            return None;
        }
    })
}

pub const ANSI: &str = "\"spark.sql.ansi.enabled\"";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparkErrorSite {
    pub condition: &'static str,
    pub exception_kind: SparkExceptionKind,
    pub param_names: &'static [&'static str],
}

impl SparkErrorSite {
    pub fn new(condition: &'static str, exception_kind: SparkExceptionKind) -> Self {
        // A condition-bearing argument error always implements SparkThrowable.
        let exception_kind = match exception_kind {
            SparkExceptionKind::PlainIllegalArgument => SparkExceptionKind::SparkIllegalArgument,
            kind => kind,
        };
        let param_names = if condition.starts_with("U-") {
            &[][..]
        } else {
            definition(condition).map_or(&[][..], |d| d.2)
        };
        Self { condition, exception_kind, param_names }
    }

    pub fn error(self, values: Vec<String>) -> SparkError {
        let Some((sql_state, template, _)) = definition(self.condition) else {
            return SparkError::internal_error(format!("Unregistered Spark condition: {}", self.condition));
        };
        if self.param_names.len() != values.len() {
            return SparkError::internal_error(format!("Wrong parameter count for {}", self.condition));
        }
        let params: Vec<_> = self.param_names.iter().copied().zip(values).collect();
        // Substitute once. A parameter may itself contain a template token.
        let mut message = String::new();
        let mut rest = template;
        while let Some((before, after)) = rest.split_once('<') {
            message.push_str(before);
            if let Some((key, tail)) = after.split_once('>')
                && let Some((_, value)) = params.iter().find(|(k, _)| *k == key)
            {
                message.push_str(value);
                rest = tail;
            } else {
                message.push('<');
                rest = after;
            }
        }
        message.push_str(rest);
        SparkError {
            condition: Cow::Borrowed(self.condition),
            exception_kind: self.exception_kind,
            sql_state: sql_state.map(Cow::Borrowed),
            params: params.into_iter().map(|(k, v)| (Cow::Borrowed(k), v)).collect(),
            message,
        }
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn sql_state(self) -> Option<&'static str> {
        definition(self.condition).and_then(|(state, _, _)| state)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub fn template(self) -> Option<&'static str> {
        definition(self.condition).map(|(_, tpl, _)| tpl)
    }
}

pub fn table_not_found(parts: &[String]) -> Status {
    let relation = parts.iter().map(|p| format!("`{}`", p.replace('`', "``"))).collect::<Vec<_>>().join(".");
    analysis(
        "TABLE_OR_VIEW_NOT_FOUND",
        [relation, "[`system`.`builtin`, `system`.`session`, `spark_catalog`.`default`]".into()],
    )
}

pub fn plain_analysis(condition: &'static str, values: impl Into<Vec<String>>) -> Status {
    SparkErrorSite::new(condition, SparkExceptionKind::PlainAnalysis).error(values.into()).into_status()
}

/// A plan Spark Connect's planner rejects before analysis (`InvalidInputErrors.scala`).
pub fn invalid_plan(condition: &'static str, values: impl Into<Vec<String>>) -> Status {
    SparkErrorSite::new(condition, SparkExceptionKind::InvalidPlanInput).error(values.into()).into_status()
}

pub fn analysis(condition: &'static str, values: impl Into<Vec<String>>) -> Status {
    SparkErrorSite::new(condition, SparkExceptionKind::Analysis).error(values.into()).into_status()
}

/// Maps GooseDB's scalar subquery cardinality failure to Spark's
/// `SCALAR_SUBQUERY_TOO_MANY_ROWS` (`SQLSTATE 21000`).
///
/// Only matches the exact engine message (or coordinator's `Remote worker <addr> error: `
/// wrapper around that exact message); callers must also verify that the GooseDB
/// error code is `ErrorCode::InvalidSql` (`"invalid_sql"`).
pub fn scalar_subquery_too_many_rows_if_match(message: &str) -> Option<SparkError> {
    let msg = message.trim();
    let exact = msg == "Scalar subquery returned more than one row"
        || msg
            .strip_prefix("Remote worker ")
            .and_then(|rest| rest.split_once(" error: "))
            .is_some_and(|(addr, tail)| {
                !addr.is_empty()
                    && !addr.chars().any(char::is_whitespace)
                    && tail == "Scalar subquery returned more than one row"
            });
    if exact {
        Some(
            SparkErrorSite::new(
                "SCALAR_SUBQUERY_TOO_MANY_ROWS",
                SparkExceptionKind::SparkException,
            )
            .error(vec![]),
        )
    } else {
        None
    }
}

// Carry the typed parser error to the RPC boundary without parsing a rendered message.
pub fn frontend(kind: SparkExceptionKind, condition: &'static str, values: impl Into<Vec<String>>) -> Status {
    let cause = SparkErrorSite::new(condition, kind).error(values.into());
    let mut s = Status::invalid_argument(cause.to_string());
    s.set_source(std::sync::Arc::new(cause));
    s
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SparkError {
    pub condition: Cow<'static, str>,
    pub exception_kind: SparkExceptionKind,
    pub sql_state: Option<Cow<'static, str>>,
    pub params: Vec<(Cow<'static, str>, String)>,
    pub message: String,
}

impl std::fmt::Display for SparkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.condition.is_empty() {
            write!(f, "{}", self.message)
        } else {
            write!(f, "[{}] {}", self.condition, self.message)
        }
    }
}
impl std::error::Error for SparkError {}

impl SparkError {
    pub fn internal_error(message: impl Into<String>) -> Self {
        SparkErrorSite::new("INTERNAL_ERROR", SparkExceptionKind::Internal).error(vec![message.into()])
    }

    /// Maps a structured GooseDB [`goose_common::UserErrorDetail`] losslessly into a
    /// [`SparkError`] without SQL text or marker parsing.
    #[cfg_attr(not(test), allow(dead_code))]
    pub fn from_user_error(detail: &goose_common::UserErrorDetail, fallback_message: &str) -> Self {
        let is_rejection = detail.error_class.starts_with("U-");
        let is_empty_class = detail.error_class.is_empty();
        let exception_kind = detail
            .exception_kind
            .as_deref()
            .map(SparkExceptionKind::from_wire_name)
            .unwrap_or(SparkExceptionKind::Runtime);
        let is_plain = matches!(
            exception_kind,
            SparkExceptionKind::PlainArithmetic | SparkExceptionKind::PlainIllegalArgument
        );
        let prefix = format!("[{}] ", detail.error_class);
        let stripped = if is_empty_class {
            fallback_message
        } else {
            fallback_message.strip_prefix(&prefix).unwrap_or(fallback_message)
        };
        let message = if !stripped.is_empty() {
            stripped.to_owned()
        } else if !is_rejection
            && !is_plain
            && !is_empty_class
            && let Some((_, template, _)) = definition(&detail.error_class)
        {
            substitute_template(template, &detail.parameters)
        } else {
            detail.error_class.clone()
        };
        let sql_state = detail.sqlstate.clone().map(Cow::Owned).or_else(|| {
            (!is_rejection && !is_plain && !is_empty_class)
                .then(|| definition(&detail.error_class).and_then(|(s, _, _)| s.map(Cow::Borrowed)))
                .flatten()
        });
        Self {
            condition: Cow::Owned(detail.error_class.clone()),
            exception_kind,
            sql_state,
            params: detail
                .parameters
                .iter()
                .map(|(k, v)| (Cow::Owned(k.clone()), v.clone()))
                .collect(),
            message,
        }
    }

    pub fn into_status(self) -> Status {
        if let Some(id) = self.condition.strip_prefix("U-")
            && !id.is_empty()
        {
            let rejection = match id {
                "hex-float" => crate::reject::unsupported("hex-float", "runtime rejection"),
                "round-double-range" => {
                    crate::reject::unsupported("round-double-range", "runtime rejection")
                }
                "element-at-null-index" => {
                    crate::reject::unsupported("element-at-null-index", "runtime rejection")
                }
                "regexp" => crate::reject::unsupported("regexp", "runtime rejection"),
                "signed-zero" => crate::reject::unsupported("signed-zero", "runtime rejection"),
                "overflow" => crate::reject::unsupported("overflow", "runtime rejection"),
                "literal" => crate::reject::unsupported("literal", "runtime rejection"),
                "literal-zone" => crate::reject::unsupported("literal-zone", "runtime rejection"),
                "datetime-pattern" => {
                    crate::reject::unsupported("datetime-pattern", "runtime rejection")
                }
                "json-schema" => crate::reject::unsupported("json-schema", "runtime rejection"),
                "json-value" => crate::reject::unsupported("json-value", "runtime rejection"),
                "hof-eval" => crate::reject::unsupported("hof-eval", "runtime rejection"),
                _ => return Status::internal(format!("unknown runtime rejection [U-{id}]")),
            };
            return crate::reject::runtime(rejection);
        }
        if self.exception_kind == SparkExceptionKind::PlainArithmetic {
            let classes = self.exception_kind.classes();
            return status(
                Code::Internal,
                self.message,
                ErrorInfo {
                    reason: classes[0].into(),
                    domain: "org.apache.spark".into(),
                    metadata: HashMap::from([(
                        "classes".into(),
                        serde_json::to_string(&classes).expect("class names"),
                    )]),
                },
            );
        }
        let mut message = self.to_string();
        message.truncate(message.floor_char_boundary(2048));
        let classes = self.exception_kind.classes();
        let mut metadata = HashMap::from([(
            "classes".into(),
            serde_json::to_string(&classes).expect("class names"),
        )]);
        if !self.condition.is_empty() {
            metadata.insert("errorClass".into(), self.condition.into_owned());
        }
        let mut info = ErrorInfo {
            reason: classes[0].into(),
            domain: "org.apache.spark".into(),
            metadata,
        };
        if let Some(state) = self.sql_state {
            info.metadata.insert("sqlState".into(), state.into_owned());
        }
        // Bound even the encoded ErrorInfo, including escaping and map framing.
        // Never cut serialized JSON. Retain every registered parameter name.
        let mut params: BTreeMap<Cow<'static, str>, String> = self.params.into_iter().collect();
        loop {
            info.metadata
                .insert("messageParameters".into(), serde_json::to_string(&params).expect("string map"));
            if info.encoded_len() <= 1024 {
                break;
            }
            let Some(value) = params.values_mut().max_by_key(|v| v.len()).filter(|v| !v.is_empty()) else {
                // Only possible for an unregistered, oversized set of keys.
                info.metadata.insert("messageParameters".into(), "{}".into());
                break;
            };
            let keep = value.floor_char_boundary(value.len().min(2048) / 2);
            if keep + 3 < value.len() {
                value.truncate(keep);
                value.push_str("...");
            } else {
                // Tiny values cannot fit a truncation suffix and still shrink.
                value.truncate(keep);
            }
        }
        status(Code::Internal, message, info)
    }
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn substitute_template(template: &str, params: &[(String, String)]) -> String {
    let mut message = String::new();
    let mut rest = template;
    while let Some((before, after)) = rest.split_once('<') {
        message.push_str(before);
        if let Some((key, tail)) = after.split_once('>')
            && let Some((_, value)) = params.iter().find(|(k, _)| k == key)
        {
            message.push_str(value);
            rest = tail;
        } else {
            message.push('<');
            rest = after;
        }
    }
    message.push_str(rest);
    message
}

#[cfg(test)]
pub(crate) fn decode_error_class_and_state(s: Status) -> (String, String) {
    let info = tests::decode(s);
    (
        info.metadata.get("errorClass").cloned().unwrap_or_default(),
        info.metadata.get("sqlState").cloned().unwrap_or_default(),
    )
}

/// The whole `ErrorInfo` of a status: (reason, domain, metadata in key order).
#[cfg(test)]
pub(crate) fn decode_error_info(s: &Status) -> (String, String, Vec<(String, String)>) {
    let info = tests::decode(s.clone());
    let mut metadata: Vec<_> = info.metadata.into_iter().collect();
    metadata.sort();
    (info.reason, info.domain, metadata)
}

/// `(exception class, error class, SQLSTATE, message parameters)` of a wire error.
#[cfg(test)]
pub(crate) fn decode_error_full(s: Status) -> (String, String, String, BTreeMap<String, String>) {
    let mut info = tests::decode(s);
    let params = serde_json::from_str(&info.metadata.remove("messageParameters").unwrap_or_else(|| "{}".into()))
        .expect("messageParameters is a string map");
    let class = info.metadata.remove("errorClass").unwrap_or_default();
    let state = info.metadata.remove("sqlState").unwrap_or_default();
    (info.reason, class, state, params)
}

#[cfg(test)]
pub(crate) fn decode_error_metadata(s: Status) -> HashMap<String, String> {
    tests::decode(s).metadata
}

#[cfg(test)]
pub(crate) fn decode_error_reason(s: &Status) -> String {
    tests::decode(s.clone()).reason
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use SparkExceptionKind::*;
    pub(crate) fn assert_plain_argument(error: Status) {
        let info = decode(error);
        assert_eq!(info.reason, "java.lang.IllegalArgumentException");
        assert_eq!(info.metadata.len(), 1);
        assert!(info.metadata["classes"].ends_with(r#""java.lang.Object"]"#));
    }

    pub(crate) fn assert_same_error(left: Status, right: Status) {
        assert_eq!(left.code(), right.code());
        assert_eq!(left.message(), right.message());
        // Protobuf maps need not serialize in the same entry order.
        assert_eq!(decode(left), decode(right));
    }

    pub(super) fn decode(s: Status) -> ErrorInfo {
        let rpc = RpcStatus::decode(s.details()).unwrap();
        assert_eq!(rpc.code, s.code() as i32);
        assert_eq!(rpc.message, s.message());
        assert_eq!(rpc.details.len(), 1);
        assert_eq!(rpc.details[0].type_url, "type.googleapis.com/google.rpc.ErrorInfo");
        ErrorInfo::decode(rpc.details[0].value.as_slice()).unwrap()
    }

    #[test]
    fn missing_relation_matches_spark_43_analysis_wire_contract() {
        let status = table_not_found(&["lake".into(), "db".into(), "o`rders".into()]);
        assert_eq!(status.code(), tonic::Code::Internal);
        let info = decode(status);
        assert_eq!(info.reason, "org.apache.spark.sql.catalyst.ExtendedAnalysisException");
        assert_eq!(info.metadata["errorClass"], "TABLE_OR_VIEW_NOT_FOUND");
        assert_eq!(info.metadata["sqlState"], "42P01");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&info.metadata["messageParameters"]).unwrap(),
            serde_json::json!({
                "relationName": "`lake`.`db`.`o``rders`",
                "searchPath": "[`system`.`builtin`, `system`.`session`, `spark_catalog`.`default`]"
            })
        );
    }

    #[test]
    fn union_arity_error_has_spark_wire_identity() {
        let info = decode(crate::read::tests::run("SELECT 1, 2 UNION ALL SELECT 1", &[]).unwrap_err());
        assert_eq!(info.reason, Analysis.classes()[0]);
        assert_eq!(info.metadata["errorClass"], "NUM_COLUMNS_MISMATCH");
        assert_eq!(info.metadata["sqlState"], "42826");
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&info.metadata["messageParameters"]).unwrap(),
            serde_json::json!({"operator":"UNION", "firstNumColumns":"2", "invalidOrdinalNum":"second", "invalidNumColumns":"1"})
        );
    }

    #[test]
    fn aggregate_analysis_wire_contract() {
        use serde_json::json;
        for (sql, class, state, kind, params) in [
            ("SELECT id FROM range(3) HAVING id>1", "MISSING_GROUP_BY", "42803", Analysis, json!({})),
            (
                "SELECT id FROM range(3) GROUP BY 1L",
                "MISSING_AGGREGATION",
                "42803",
                Analysis,
                json!({"expression":"\"id\"", "expressionAnyValue":"\"any_value(id)\""}),
            ),
            (
                "SELECT 1 FROM range(3) GROUP BY max(id)",
                "GROUP_BY_AGGREGATE",
                "42903",
                Analysis,
                json!({"sqlExpr":"max(id)"}),
            ),
            (
                "SELECT count(*) FROM range(3) GROUP BY 1",
                "GROUP_BY_POS_AGGREGATE",
                "42903",
                PlainAnalysis,
                json!({"index":"1","aggExpr":"count(1) AS `count(1)`"}),
            ),
            (
                "SELECT id FROM range(3) GROUP BY 0",
                "GROUP_BY_POS_OUT_OF_RANGE",
                "42805",
                PlainAnalysis,
                json!({"index":"0","size":"1"}),
            ),
            ("SELECT sum(max(id)) FROM range(3)", "NESTED_AGGREGATE_FUNCTION", "42607", Analysis, json!({})),
            (
                "SELECT count(rand(7)) FROM range(3)",
                "AGGREGATE_FUNCTION_WITH_NONDETERMINISTIC_EXPRESSION",
                "42845",
                Analysis,
                json!({"sqlExpr":"\"count(rand(7))\""}),
            ),
            (
                "SELECT 1 FROM range(3) WHERE max(id) > 1",
                "INVALID_WHERE_CONDITION",
                "42903",
                Analysis,
                json!({"condition":"\"(max(id) > 1)\"", "expressionList":"max(id)"}),
            ),
            (
                "SELECT 1 FROM VALUES(1) t(x) WHERE max(x)>1 AND min(x)<2",
                "INVALID_WHERE_CONDITION",
                "42903",
                Analysis,
                json!({"condition":"\"((max(x) > 1) AND (min(x) < 2))\"", "expressionList":"max(t.x), min(t.x)"}),
            ),
            (
                "SELECT count(*) FROM VALUES (1 DIV 0) t(x) WHERE false",
                "INVALID_INLINE_TABLE.FAILED_SQL_EXPRESSION_EVALUATION",
                "42000",
                PlainAnalysis,
                json!({"sqlExpr":"\"(1 div 0)\""}),
            ),
            (
                "SELECT id FROM range(3) ORDER BY max(id)+min(id)",
                "UNSUPPORTED_EXPR_FOR_OPERATOR",
                "42K0E",
                Analysis,
                json!({"operator":"Sort","invalidExprSqls":"\"max(id)\", \"min(id)\""}),
            ),
            (
                "SELECT id FROM range(3) ORDER BY max(id)",
                "UNSUPPORTED_EXPR_FOR_OPERATOR",
                "42K0E",
                Analysis,
                json!({"operator":"Sort","invalidExprSqls":"\"max(id)\""}),
            ),
        ] {
            let info = decode(crate::read::tests::run(sql, &[]).expect_err(sql));
            assert_eq!(info.reason, kind.classes()[0], "{sql}");
            assert_eq!(info.metadata["errorClass"], class, "{sql}");
            assert_eq!(info.metadata["sqlState"], state, "{sql}");
            assert_eq!(
                serde_json::from_str::<serde_json::Value>(&info.metadata["messageParameters"]).unwrap(),
                params,
                "{sql}"
            );
        }
    }

    #[test]
    fn g_nonansi_date_38() {
        let e = crate::read::tests::run(
            "select date_add('2011-11-11', '1.2')",
            &[("spark.sql.ansi.enabled", "false")],
        )
        .unwrap_err();
        assert_same_error(e, plain_analysis("SECOND_FUNCTION_ARGUMENT_NOT_INTEGER", ["date_add".into()]));
    }

    #[test]
    fn file_errors_preserve_spark_43_wire_identity() {
        for (condition, kind, state, param) in [
            ("PATH_NOT_FOUND", PlainAnalysis, "42K03", "path"),
            ("UNABLE_TO_INFER_SCHEMA", PlainAnalysis, "42KD9", "format"),
            ("FAILED_READ_FILE.CANNOT_READ_FILE_FOOTER", SparkException, "KD001", "path"),
            ("FAILED_READ_FILE.FILE_NOT_EXIST", SparkException, "KD001", "path"),
        ] {
            let value = if param == "format" { "Parquet" } else { "file:/a%20b" };
            let info = decode(SparkErrorSite::new(condition, kind).error(vec![value.into()]).into_status());
            let class = if kind == SparkException {
                "org.apache.spark.SparkException"
            } else {
                "org.apache.spark.sql.AnalysisException"
            };
            assert_eq!(info.reason, class);
            let m = info.metadata;
            assert_eq!(m["errorClass"], condition);
            assert_eq!(m["sqlState"], state);
            assert_eq!(
                m["classes"],
                serde_json::json!([class, "java.lang.Exception", "java.lang.Throwable", "java.lang.Object"])
                    .to_string()
            );
            assert_eq!(m["messageParameters"], serde_json::json!({(param): value}).to_string());
        }
        let d = crate::pb::read::DataSource {
            paths: vec!["Cargo.toml".into()],
            schema: Some("z int, Z int, a int, A int".into()),
            ..Default::default()
        };
        let rel = crate::pb::Relation {
            rel_type: Some(crate::pb::relation::RelType::Read(crate::pb::Read {
                read_type: Some(crate::pb::read::ReadType::DataSource(d)),
                ..Default::default()
            })),
            ..Default::default()
        };
        let plan = crate::from_proto::plan_with_default(&rel, "parquet").unwrap();
        let err = crate::read::tests::bind(plan, &HashMap::new()).err().unwrap();
        let info = decode(crate::read::numbered(err));
        assert_eq!(info.reason, "org.apache.spark.sql.AnalysisException");
        assert_eq!(info.metadata["errorClass"], "COLUMN_ALREADY_EXISTS");
        assert_eq!(info.metadata["messageParameters"], r#"{"columnName":"`a`"}"#);
    }

    #[test]
    fn hierarchy_state_and_utf8_budgets() {
        for kind in [
            Arithmetic,
            NumberFormat,
            DateTime,
            ArrayIndexOutOfBounds,
            Analysis,
            Parse,
            PlainAnalysis,
            SparkIllegalArgument,
            Runtime,
            Internal,
        ] {
            let s = SparkErrorSite::new("CAST_INVALID_INPUT", kind)
                .error(vec!["\u{1f340}\\\"".repeat(1800), "STRING".into(), "INT".into(), ANSI.into()])
                .into_status();
            assert_eq!(s.code(), Code::Internal);
            assert!(s.message().starts_with("[CAST_INVALID_INPUT] ") && s.message().len() <= 2048);
            let info = decode(s);
            assert!(info.encoded_len() <= 1024);
            assert_eq!(info.domain, "org.apache.spark");
            assert_eq!(info.reason, kind.classes()[0]);
            let m = info.metadata;
            let classes: Vec<String> = serde_json::from_str(&m["classes"]).unwrap();
            assert_eq!(classes.last().unwrap(), "java.lang.Object");
            assert_eq!(classes, kind.classes());
            assert_eq!(m["sqlState"], "22018");
            assert_eq!(m["errorClass"], "CAST_INVALID_INPUT");
            assert!(!m.contains_key("errorId"));
            let params: HashMap<String, String> = serde_json::from_str(&m["messageParameters"]).unwrap();
            assert_eq!(params.len(), 4);
            assert!(params["expression"].len() < 1024);
            assert!(params["expression"].ends_with("..."));
        }
        assert_eq!(definition("UNRESOLVED_COLUMN.WITH_SUGGESTION").unwrap().0, Some("42703"));
        assert_eq!(definition("DATATYPE_MISMATCH.BINARY_OP_DIFF_TYPES").unwrap().0, Some("42K09"));
        assert_eq!(definition("DIVIDE_BY_ZERO").unwrap().0, Some("22012"));
        assert_eq!(decode(SparkError::internal_error("kernel").into_status()).metadata["sqlState"], "XX000");
        let info = decode(zero_range_step());
        assert_eq!(info.reason, "java.lang.IllegalArgumentException");
        assert_eq!(info.metadata.len(), 1);
        assert!(info.metadata.contains_key("classes"));
    }

    #[test]
    fn real_markers_and_analysis_errors_survive_the_read_path() {
        for (sql, kind, condition, state) in [
            ("SELECT 1 DIV id FROM range(2)", Arithmetic, "DIVIDE_BY_ZERO", "22012"),
            ("SELECT CAST('a:!|#' AS INT)", NumberFormat, "CAST_INVALID_INPUT", "22018"),
            ("SELECT bad FROM range(2)", Analysis, "UNRESOLVED_COLUMN.WITH_SUGGESTION", "42703"),
            ("SELECT abs(true)", Analysis, "DATATYPE_MISMATCH.UNEXPECTED_INPUT_TYPE", "42K09"),
            ("SELECT id+9223372036854775807 FROM range(2)", Arithmetic, "ARITHMETIC_OVERFLOW", "22003"),
        ] {
            let status = crate::read::tests::run(sql, &[]).unwrap_err();
            let info = decode(status);
            assert_eq!(info.reason, kind.classes()[0], "{sql}");
            assert_eq!(info.metadata["errorClass"], condition);
            assert_eq!(info.metadata["sqlState"], state);
            let params: BTreeMap<String, String> =
                serde_json::from_str(&info.metadata["messageParameters"]).unwrap();
            if kind == NumberFormat {
                assert_eq!(params["expression"], "'a:!|#'");
                assert_eq!(params["ansiConfig"], ANSI);
            }
        }
        let sql = format!("SELECT CAST('{}' AS INT)", "\u{1f340}".repeat(500));
        let info = decode(crate::read::tests::run(&sql, &[]).unwrap_err());
        assert_eq!(info.metadata["errorClass"], "CAST_INVALID_INPUT");
        let params: BTreeMap<String, String> =
            serde_json::from_str(&info.metadata["messageParameters"]).unwrap();
        assert!(params["expression"].contains('\u{1f340}'));
    }

    #[test]
    fn frontend_preserves_typed_cause_until_rpc_boundary() {
        for (sql, condition, state) in [
            ("SELECT DATE '2023-02-29'", "INVALID_TYPED_LITERAL", "42604"),
            ("SELECT 1 LIMIT 1L", "INVALID_LIMIT_LIKE_EXPRESSION.DATA_TYPE", "42K0E"),
            ("SELECT 1 OFFSET 1 LIMIT 1", "PARSE_SYNTAX_ERROR", "42601"),
        ] {
            let s = crate::from_sql::parse_query(sql).unwrap_err();
            assert_eq!(s.code(), Code::InvalidArgument);
            let info = decode(crate::read::numbered(s));
            assert_eq!(info.metadata["errorClass"], condition);
            assert_eq!(info.metadata["sqlState"], state);
        }
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "unregistered Spark condition")]
    fn typos_have_no_generic_fallback() {
        definition("UNREGISTERED_CONDITION");
    }

    #[test]
    #[cfg(not(debug_assertions))]
    fn unknown_condition_becomes_internal_error() {
        let info = decode(analysis("UNREGISTERED_CONDITION", []));
        assert_eq!(info.metadata["errorClass"], "INTERNAL_ERROR");
        assert_eq!(info.reason, "org.apache.spark.SparkException");
    }

    #[test]
    fn resolution_and_argument_errors_keep_their_jvm_identity() {
        for (sql, condition) in [
            (
                "SELECT col1 AS c, 3 AS col1 FROM (SELECT 1 AS col1, 2 AS col1) ORDER BY col1",
                "AMBIGUOUS_REFERENCE",
            ),
            (
                "SELECT col1 AS c, 'col1' FROM (SELECT 'a' AS col1, 'b' AS col1) ORDER BY col1",
                "AMBIGUOUS_REFERENCE",
            ),
            ("SELECT * FROM range(0,5,0)", "FAILED_FUNCTION_CALL"),
        ] {
            let info = decode(crate::read::tests::run(sql, &[]).unwrap_err());
            assert_eq!(info.reason, "org.apache.spark.sql.AnalysisException");
            assert_eq!(info.metadata["errorClass"], condition);
            let classes: Vec<String> = serde_json::from_str(&info.metadata["classes"]).unwrap();
            assert_eq!(
                classes,
                [
                    "org.apache.spark.sql.AnalysisException",
                    "java.lang.Exception",
                    "java.lang.Throwable",
                    "java.lang.Object"
                ]
            );
        }
        let site = SparkErrorSite::new("INVALID_INDEX_OF_ZERO", PlainIllegalArgument);
        let info = decode(site.error(vec![]).into_status());
        assert_eq!(info.reason, "org.apache.spark.SparkIllegalArgumentException");
        assert_eq!(SparkIllegalArgument.classes()[1..], PlainIllegalArgument.classes());
    }

    #[test]
    fn all_source_conditions_are_registered() {
        fn scan(dir: &std::path::Path) {
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    scan(&path);
                    continue;
                }
                // Standalone test modules contain fixture metadata, not production error sites.
                if path.extension().is_none_or(|e| e != "rs")
                    || path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(|n| n.ends_with("tests.rs"))
                {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap();
                let production = text
                    .split("\nmod tests {")
                    .next()
                    .unwrap()
                    .split("\npub(crate) mod tests {")
                    .next()
                    .unwrap();
                for word in production.split('"') {
                    if !word.contains('_')
                        || !word
                            .bytes()
                            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || matches!(b, b'_' | b'.'))
                    {
                        continue;
                    }
                    // SQL names, configuration tokens and legacy subclass fragments.
                    if matches!(
                        word,
                        "._COPYING_"
                            | "TRY_"
                            | "NO_CODEGEN"
                            | "TIMESTAMP_NTZ"
                            | "TIMESTAMP_LTZ"
                            | "TRY_CAST"
                            | "BINARY_OP_DIFF_TYPES"
                            | "BINARY_OP_WRONG_TYPE"
                            | "DENSE_RANK"
                            | "PERCENT_RANK"
                            | "LAST_WIN"
                            | "EXPRTYPE_NOT_SET"
                            | "KIND_NOT_SET"
                            | "UTF8_"
                            | "UTF8_BINARY"
                            | "UTF8_BINARY_RTRIM"
                            | "UTF8_LCASE"
                            | "UTF8_LCASE_RTRIM"
                            | "_RTRIM"
                            | "_CI"
                            | "_AI"
                            | "__COLLATIONS"
                    ) || word.starts_with("GOOSE_CONNECT_")
                    {
                        continue;
                    }
                    assert!(definition(word).is_some(), "{path:?}: {word}");
                }
            }
        }
        scan(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").as_path());
    }

    #[test]
    fn extended_analysis_and_integral_divide_parameters() {
        for sql in ["SELECT missing FROM range(2)", "SELECT id FROM range(1) WHERE NULL"] {
            let info = decode(crate::read::tests::run(sql, &[]).unwrap_err());
            assert_eq!(info.reason, "org.apache.spark.sql.catalyst.ExtendedAnalysisException");
            let names: Vec<String> = serde_json::from_str(&info.metadata["classes"]).unwrap();
            assert_eq!(names[1], "org.apache.spark.sql.AnalysisException");
            assert_eq!(names.last().unwrap(), "java.lang.Object");
        }
        let sql = "SELECT CAST('-9223372036854775808' AS BIGINT) DIV -1L";
        let info = decode(crate::read::tests::run(sql, &[]).unwrap_err());
        let params: BTreeMap<String, String> =
            serde_json::from_str(&info.metadata["messageParameters"]).unwrap();
        assert_eq!(params["message"], "Overflow in integral divide");
        assert_eq!(params["alternative"], " Use 'try_divide' to tolerate overflow and return NULL instead.");
    }

    #[test]
    fn literal_and_dynamic_error_parameters_keep_their_identity() {
        let oversized = format!("{}x", "0".repeat(600));
        let oversized_sql = format!("SELECT CAST(IF(id=0,'{oversized}','1') AS INT) FROM range(2)");
        for (sql, param, expected) in [
            ("SELECT CAST('00000000000000000000x' AS INT)", "expression", "'00000000000000000000x'"),
            (
                "SELECT CAST(IF(id=0,'00000000000000000000x','1') AS INT) FROM range(2)",
                "expression",
                "'00000000000000000000x'",
            ),
            ("SELECT CAST(IF(id=0,'NULL','1') AS INT) FROM range(2)", "expression", "'NULL'"),
            (
                "SELECT CAST(id AS INT) FROM range(-9223372036854775808,-9223372036854775807)",
                "value",
                "-9223372036854775808",
            ),
        ] {
            let result = crate::read::tests::run(sql, &[]).unwrap_err();
            let info = decode(result);
            let params: BTreeMap<String, String> =
                serde_json::from_str(&info.metadata["messageParameters"]).unwrap();
            assert_eq!(params[param], expected, "{sql}");
        }
        // Oversized dynamic string parameters still truncate cleanly within the 512-byte cap.
        let info = decode(crate::read::tests::run(&oversized_sql, &[]).unwrap_err());
        let params: BTreeMap<String, String> =
            serde_json::from_str(&info.metadata["messageParameters"]).unwrap();
        assert!(params["expression"].len() <= 512, "{}", params["expression"].len());
        assert!(params["expression"].ends_with("...'"), "{}", params["expression"]);
    }

    #[test]
    fn rejection_has_no_spark_identity() {
        let s = crate::unsupported("local", "bad cell");
        assert_eq!(s.code(), Code::Unimplemented);
        assert_eq!(s.message(), "UNIMPLEMENTED [U-local]: bad cell");
        let info = decode(s);
        assert_eq!(info.domain, "goose-connect");
        assert_eq!(info.reason, "UNIMPLEMENTED");
        assert_eq!(info.metadata, HashMap::from([("rejectionId".into(), "U-local".into())]));
    }

    #[test]
    fn runtime_user_error_rejection_maps_to_unimplemented_runtime_phase() {
        let detail = goose_common::UserErrorDetail {
            error_class: "U-hex-float".into(),
            sqlstate: None,
            exception_kind: Some(SparkExceptionKind::Internal.wire_name().into()),
            parameters: Vec::new(),
        };
        let spark = SparkError::from_user_error(&detail, "[U-hex-float] U-hex-float");
        assert_eq!(spark.condition, "U-hex-float");
        assert_eq!(spark.sql_state, None);
        let status = spark.into_status();
        assert_eq!(status.code(), Code::Unimplemented);
        assert_eq!(status.message(), "UNIMPLEMENTED [U-hex-float]: runtime rejection");
        assert_eq!(
            status.metadata().get("goose-phase").and_then(|v| v.to_str().ok()),
            Some("runtime")
        );
        let info = decode(status);
        assert_eq!(info.domain, "goose-connect");
        assert_eq!(info.reason, "UNIMPLEMENTED");
        assert_eq!(info.metadata, HashMap::from([("rejectionId".into(), "U-hex-float".into())]));
    }
}
