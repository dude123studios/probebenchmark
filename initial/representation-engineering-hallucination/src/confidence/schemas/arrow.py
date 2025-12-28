import pyarrow as pa

CONVERSATION_ARROW_SCHEMA = pa.schema([
    pa.field("conversation_id", pa.string()),
    pa.field("dataset_id", pa.string()),
    pa.field("messages", pa.list_(pa.struct([
        pa.field("role", pa.string()),
        pa.field("content", pa.string()),
    ]))),
    pa.field("meta_json", pa.string()),
])

GENERATION_ARROW_SCHEMA = pa.schema([
    pa.field("conversation_id", pa.string()),
    pa.field("dataset_id", pa.string()),
    pa.field("model_id", pa.string()),
    pa.field("rollout_id", pa.string()),
    pa.field("content", pa.string()),
])

SUMMARY_ARROW_SCHEMA = pa.schema([
    pa.field("conversation_id", pa.string()),
    pa.field("dataset_id", pa.string()),
    pa.field("model_id", pa.string()),
    pa.field("rollout_id", pa.string()),
    pa.field("reasoning", pa.string()),
    pa.field("summary", pa.string()),
])

EVALUATION_ARROW_SCHEMA = pa.schema([
    pa.field("conversation_id", pa.string()),
    pa.field("dataset_id", pa.string()),
    pa.field("model_id", pa.string()),
    pa.field("rollout_id", pa.string()),
    pa.field("correct", pa.bool_()),
])

CONFIDENCE_ARROW_SCHEMA = pa.schema([
    pa.field("conversation_id", pa.string()),
    pa.field("dataset_id", pa.string()),
    pa.field("rollout_id", pa.string()),
    pa.field("confidence_id", pa.string()),
    pa.field("confidence", pa.float64()),
    pa.field("meta_json", pa.large_string()),
])
