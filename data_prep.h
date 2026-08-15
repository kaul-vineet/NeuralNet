#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace data_prep {

struct FieldAssignment {
    std::string field_name;
    std::string code_group;
    std::string role;
};

struct FeatureSettings {
    bool use_binary = true;
    bool use_cyclical = true;
    bool use_continuous = true;
    bool use_categorical = true;
    std::vector<std::string> include_only;
    std::vector<std::string> exclude;
};

struct Sample {
    std::vector<double> features;
    double target;
};

struct PreparedData {
    std::vector<Sample> samples;
    std::vector<std::string> feature_names;
    size_t validation_start;
};

PreparedData prepare_railway_data(const std::string& csv_path,
                                  size_t max_samples,
                                  unsigned int random_seed = 1337,
                                  const FeatureSettings& settings = FeatureSettings(),
                                  bool use_validation_split = true,
                                  bool require_target = true);

std::vector<FieldAssignment> get_railway_field_map();

} // namespace data_prep