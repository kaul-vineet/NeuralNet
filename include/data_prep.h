#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace data_prep {

// -----------------------------------------------------------------------------
// FieldAssignment: a metadata record describing one raw CSV column.
//
// A table like this acts as a schema dictionary. It tells the program:
//   - the real column name in the CSV
//   - the logical type of the value (binary, cyclical, continuous, categorical)
//   - whether it is a feature, target, leakage field, or an identifier to ignore
// -----------------------------------------------------------------------------
struct FieldAssignment {
    std::string field_name;
    std::string code_group;
    std::string role;
};

// -----------------------------------------------------------------------------
// FeatureSettings: user-level switches for the preprocessing pipeline.
//
// These flags let us include or exclude groups without rewiring the schema.
// For example, a user may want to ignore cyclical features or one-hot encoded
// categories while keeping the rest of the dataset intact.
// -----------------------------------------------------------------------------
struct FeatureSettings {
    bool use_binary = true;
    bool use_cyclical = true;
    bool use_continuous = true;
    bool use_categorical = true;
    std::vector<std::string> include_only;
    std::vector<std::string> exclude;
};

// -----------------------------------------------------------------------------
// DatasetSchema: the contract for a dataset.
//
// This is the key abstraction that removes hardcoded dataset assumptions.
// Instead of baking any one dataset name directly into the training code, we
// describe the dataset with a schema: which columns are binary, which are
// cyclical, which are continuous, which are categorical, and which column is the target.
// -----------------------------------------------------------------------------
struct DatasetSchema {
    std::string target_column = "is_delayed";
    std::vector<std::string> binary_columns;
    std::vector<std::string> cyclical_columns;
    std::vector<std::string> continuous_columns;
    std::vector<std::string> categorical_columns;
    std::vector<std::string> ignore_columns;
    std::vector<double> cyclical_periods;

    // A schema is considered empty when it has no useful mapping information.
    bool empty() const {
        return binary_columns.empty() && cyclical_columns.empty() &&
               continuous_columns.empty() && categorical_columns.empty() &&
               ignore_columns.empty() && target_column.empty();
    }
};

// -----------------------------------------------------------------------------
// Sample: one row after preprocessing.
//
// The neural network expects every row to be a flat numeric vector. A sample is
// therefore a list of numeric features plus the target label that the model is
// trying to predict.
// -----------------------------------------------------------------------------
struct Sample {
    std::vector<double> features;
    double target;
};

// -----------------------------------------------------------------------------
// PreparedData: the final dataset structure used by the trainer.
//
// feature_names tells us the meaning of each numeric column in the feature vector.
// validation_start marks where the validation split begins, so we can train on the
// first 80% and evaluate on the last 20% without leakage.
// -----------------------------------------------------------------------------
struct PreparedData {
    std::vector<Sample> samples;
    std::vector<std::string> feature_names;
    size_t validation_start;
};

// -----------------------------------------------------------------------------
// Generic entry point for any dataset.
//
// This function reads a CSV file, applies the supplied schema, preprocesses each
// column into numeric input, and returns the final training-ready data.
// -----------------------------------------------------------------------------
PreparedData prepare_data(const std::string& csv_path,
                          const DatasetSchema& schema,
                          size_t max_samples,
                          unsigned int random_seed = 1337,
                          const FeatureSettings& settings = FeatureSettings(),
                          bool use_validation_split = true,
                          bool require_target = true);

// -----------------------------------------------------------------------------
// Generic entry point for a dataset-specific schema.
//
// This is the preferred API for the project. It lets the same preprocessing
// pipeline work across different CSV datasets by changing only the schema.
// -----------------------------------------------------------------------------
PreparedData prepare_dataset_data(const std::string& csv_path,
                                 size_t max_samples,
                                 unsigned int random_seed = 1337,
                                 const FeatureSettings& settings = FeatureSettings(),
                                 bool use_validation_split = true,
                                 bool require_target = true);

// -----------------------------------------------------------------------------
// Compatibility wrappers for older project code.
//
// These wrappers keep historical example calls working while the project uses the
// generic schema-driven API as the canonical interface.
// -----------------------------------------------------------------------------
PreparedData prepare_legacy_data(const std::string& csv_path,
                                size_t max_samples,
                                unsigned int random_seed = 1337,
                                const FeatureSettings& settings = FeatureSettings(),
                                bool use_validation_split = true,
                                bool require_target = true);

// -----------------------------------------------------------------------------
// Example schema and field map.
//
// These are sample metadata objects to show how a schema can be defined. They are
// intentionally easy to replace with any new dataset configuration.
// -----------------------------------------------------------------------------
DatasetSchema get_default_example_schema();
std::vector<FieldAssignment> get_example_field_map();

// Backward-compatible names kept for existing code.
DatasetSchema get_default_legacy_schema();
std::vector<FieldAssignment> get_legacy_field_map();

} // namespace data_prep