#include "data_prep.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

namespace data_prep {

// -----------------------------------------------------------------------------
// Field map for the railway example dataset.
//
// This acts like a dictionary for the project. Each row says:
//   - which CSV column it refers to
//   - what logical category that column belongs to
//   - whether the field is a feature, target, leakage signal, or an identifier to ignore
//
// This is the human-readable metadata behind the schema-driven pipeline.
// -----------------------------------------------------------------------------
std::vector<FieldAssignment> get_railway_field_map() {
    return {
        {"journey_id", "identifier", "unused_in_v1"},
        {"train_number", "identifier", "unused_in_v1"},
        {"train_type", "categorical", "feature"},
        {"departure_date", "identifier", "unused_in_v1"},
        {"year", "unused", "unused_in_v1"},
        {"month", "cyclical", "feature"},
        {"day_of_week", "cyclical", "feature"},
        {"departure_hour", "cyclical", "feature"},
        {"is_weekend", "binary", "feature"},
        {"is_night_departure", "binary", "feature"},
        {"is_peak_hour", "binary", "feature"},
        {"is_festival_season", "binary", "feature"},
        {"season", "categorical", "feature"},
        {"zone", "unused", "unused_in_v1"},
        {"zone_abbr", "categorical", "feature"},
        {"source_station_category", "categorical", "feature"},
        {"destination_station_category", "categorical", "feature"},
        {"zone_congestion_index", "continuous", "feature"},
        {"zone_fog_index", "continuous", "feature"},
        {"distance_km", "continuous", "feature"},
        {"num_scheduled_stops", "continuous", "feature"},
        {"scheduled_travel_hours", "continuous", "feature"},
        {"track_doubled", "binary", "feature"},
        {"is_hdn_route", "binary", "feature"},
        {"traction_type", "categorical", "feature"},
        {"is_electrified", "binary", "feature"},
        {"psr_count", "continuous", "feature"},
        {"is_circular_route", "binary", "feature"},
        {"is_monsoon_season", "binary", "feature"},
        {"is_fog_risk", "binary", "feature"},
        {"fog_risk_score", "continuous", "feature"},
        {"season_severity_score", "continuous", "feature"},
        {"loco_age_years", "continuous", "feature"},
        {"coach_age_years", "continuous", "feature"},
        {"has_lhb_coaches", "binary", "feature"},
        {"is_rake_shared", "binary", "feature"},
        {"maintenance_score", "continuous", "feature"},
        {"seat_utilisation_pct", "continuous", "feature"},
        {"is_overloaded", "binary", "feature"},
        {"late_incoming_rake", "binary", "feature"},
        {"is_special_train", "binary", "feature"},
        {"route_historical_ontime_pct", "continuous", "feature"},
        {"primary_delay_cause", "leakage", "do_not_use_as_feature"},
        {"delay_minutes", "leakage", "do_not_use_as_feature"},
        {"is_delayed", "target", "target_label"}
    };
}

// -----------------------------------------------------------------------------
// Default railway schema.
//
// This is the project’s example schema. It tells the generic pipeline how to
// interpret the railway CSV file without hardcoding logic in the training phase.
// You can copy this pattern to build a schema for another dataset.
// -----------------------------------------------------------------------------
DatasetSchema get_default_railway_schema() {
    DatasetSchema schema;
    schema.target_column = "is_delayed";
    schema.binary_columns = {
        "is_weekend", "is_night_departure", "is_peak_hour",
        "is_festival_season", "track_doubled", "is_hdn_route",
        "is_electrified", "is_circular_route", "is_monsoon_season",
        "is_fog_risk", "has_lhb_coaches", "is_rake_shared",
        "is_overloaded", "late_incoming_rake", "is_special_train"
    };
    schema.cyclical_columns = {"month", "day_of_week", "departure_hour"};
    schema.cyclical_periods = {12.0, 7.0, 24.0};
    schema.continuous_columns = {
        "distance_km", "num_scheduled_stops", "scheduled_travel_hours",
        "psr_count", "fog_risk_score", "zone_fog_index",
        "zone_congestion_index", "season_severity_score", "loco_age_years",
        "coach_age_years", "maintenance_score", "seat_utilisation_pct",
        "route_historical_ontime_pct"
    };
    schema.categorical_columns = {
        "train_type", "season", "zone_abbr", "source_station_category",
        "destination_station_category", "traction_type"
    };
    schema.ignore_columns = {"journey_id", "train_number", "departure_date", "year", "zone"};
    return schema;
}

namespace {

// -----------------------------------------------------------------------------
// normalize_periods
//
// Some cyclical features need a period such as 12 for months or 24 for hours.
// If a dataset does not provide a period for a cyclical field, we default to 1.0
// so the code does not divide by zero and the model remains numerically stable.
// -----------------------------------------------------------------------------
std::vector<double> normalize_periods(const DatasetSchema& schema, size_t count) {
    std::vector<double> periods = schema.cyclical_periods;
    periods.resize(count, 1.0);
    for (double& period : periods) {
        if (period <= 0.0) {
            period = 1.0;
        }
    }
    return periods;
}

// -----------------------------------------------------------------------------
// A vector is a dynamic array in C++. Here it stores feature names in a single
// ordered list. We group the columns into categories so the preprocessing logic
// can handle them consistently.
//
// binary_names: 0/1 flags such as is_weekend or is_overloaded
// cyclical_names: time-like values that wrap around (month, weekday, hour)
// continuous_names: numeric signals with a scale, such as distance or score
// categorical_names: text labels that are converted to one-hot indicators

// A struct groups several related values into one record. This represents one
// row from the CSV after we have parsed it into typed fields.
//
// - binary: all 0/1 flags for the row
// - cyclical: month, weekday, and hour values captured as numeric angles
// - continuous: real-valued measurements like distance or score
// - categorical: text labels such as train_type or zone_abbr
// - target: the correct output label, typically is_delayed
struct RawSample {
    std::vector<double> binary;
    std::array<double, 3> cyclical;
    std::vector<double> continuous;
    std::vector<std::string> categorical;
    double target;
};

// -----------------------------------------------------------------------------
// CSV parsing helper
// -----------------------------------------------------------------------------
// Real CSV files often contain quoted values such as "A, B". We cannot simply
// split on every comma because a comma inside a quoted string is part of the value.
// This function walks the characters one-by-one and keeps track of whether we are
// inside quotes so the row is split safely.
// -----------------------------------------------------------------------------
std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool in_quotes = false;

    for (size_t i = 0; i < line.size(); ++i) {
        const char character = line[i];
        if (character == '"') {
            if (in_quotes && i + 1 < line.size() && line[i + 1] == '"') {
                field += '"';
                ++i;
            } else {
                in_quotes = !in_quotes;
            }
        } else if (character == ',' && !in_quotes) {
            fields.push_back(field);
            field.clear();
        } else {
            field += character;
        }
    }
    fields.push_back(field);
    return fields;
}

// -----------------------------------------------------------------------------
// Feature gate
// -----------------------------------------------------------------------------
// Before training, we may want to include or exclude specific columns.
// This function implements that filter: it first checks optional include-only
// restrictions, then removes any name found in the exclusion list.
bool is_allowed_feature_name(const std::string& feature_name,
                            const data_prep::FeatureSettings& settings) {
    if (!settings.include_only.empty()) {
        const bool explicitly_included = std::find(settings.include_only.begin(),
                                                  settings.include_only.end(),
                                                  feature_name) != settings.include_only.end();
        if (!explicitly_included) {
            return false;
        }
    }
    return std::find(settings.exclude.begin(), settings.exclude.end(), feature_name)
        == settings.exclude.end();
}

// After a feature group is defined, we filter by the active settings. This
// ensures that the same feature list is used consistently across train and test
// data preparation.
std::vector<std::string> filter_feature_names(const std::vector<std::string>& names,
                                             const data_prep::FeatureSettings& settings) {
    std::vector<std::string> filtered;
    filtered.reserve(names.size());
    for (const auto& name : names) {
        if (is_allowed_feature_name(name, settings)) {
            filtered.push_back(name);
        }
    }
    return filtered;
}

// -----------------------------------------------------------------------------
// Column indexing
// -----------------------------------------------------------------------------
// Once we read the CSV header, we map each logical column name to its position in
// the row. This lets us work with names like "is_delayed" instead of a brittle
// numeric offset such as column 44.
size_t column_index(const std::vector<std::string>& headers,
                    const std::string& name) {
    const auto position = std::find(headers.begin(), headers.end(), name);
    if (position == headers.end()) {
        throw std::runtime_error("Missing column: " + name);
    }
    return static_cast<size_t>(std::distance(headers.begin(), position));
}

std::vector<size_t> column_indices(const std::vector<std::string>& headers,
                                   const std::vector<std::string>& names) {
    std::vector<size_t> indices;
    indices.reserve(names.size());
    for (const auto& name : names) {
        indices.push_back(column_index(headers, name));
    }
    return indices;
}

// -----------------------------------------------------------------------------
// Main CSV loader
// -----------------------------------------------------------------------------
// This function reads the file row-by-row, picks out the configured feature columns,
// and transforms each row into a structured RawSample object. That RawSample is
// easier for the rest of the pipeline to work with because the columns are already
// grouped by type: binary, cyclical, continuous, and categorical.
std::vector<RawSample> load_raw_samples(const std::string& csv_path,
                                        size_t max_samples,
                                        const DatasetSchema& schema,
                                        const FeatureSettings& settings,
                                        bool require_target) {
    std::ifstream file(csv_path);
    if (!file) {
        throw std::runtime_error("Could not open training data: " + csv_path);
    }

    std::string line;
    if (!std::getline(file, line)) {
        throw std::runtime_error("Training data is empty: " + csv_path);
    }

    const auto headers = parse_csv_row(line);
    const auto binary_names_to_read = settings.use_binary ? filter_feature_names(schema.binary_columns, settings) : std::vector<std::string>{};
    const auto cyclical_names_to_read = settings.use_cyclical ? filter_feature_names(schema.cyclical_columns, settings) : std::vector<std::string>{};
    const auto continuous_names_to_read = settings.use_continuous ? filter_feature_names(schema.continuous_columns, settings) : std::vector<std::string>{};
    const auto categorical_names_to_read = settings.use_categorical ? filter_feature_names(schema.categorical_columns, settings) : std::vector<std::string>{};

    const auto binary_indices = column_indices(headers, binary_names_to_read);
    const auto cyclical_indices = column_indices(headers, cyclical_names_to_read);
    const auto continuous_indices = column_indices(headers, continuous_names_to_read);
    const auto categorical_indices = column_indices(headers, categorical_names_to_read);
    const bool has_target = std::find(headers.begin(), headers.end(), schema.target_column) != headers.end();
    const size_t target_index = (require_target || has_target)
        ? column_index(headers, schema.target_column)
        : 0;

    std::vector<RawSample> samples;
    samples.reserve(max_samples);
    while (samples.size() < max_samples && std::getline(file, line)) {
        const auto fields = parse_csv_row(line);
        if (fields.size() != headers.size()) {
            continue;
        }

        try {
            RawSample sample;
            for (size_t index : binary_indices) {
                sample.binary.push_back(std::stod(fields[index]));
            }
            for (size_t i = 0; i < cyclical_indices.size(); ++i) {
                sample.cyclical[i] = std::stod(fields[cyclical_indices[i]]);
            }
            for (size_t index : continuous_indices) {
                sample.continuous.push_back(std::stod(fields[index]));
            }
            for (size_t index : categorical_indices) {
                sample.categorical.push_back(fields[index]);
            }
            sample.target = (require_target || has_target) ? std::stod(fields[target_index]) : 0.0;
            samples.push_back(std::move(sample));
        } catch (const std::exception&) {
            // Skip rows with missing or malformed numeric values.
        }
    }

    if (samples.size() < 2) {
        throw std::runtime_error("Not enough valid rows in training data");
    }
    return samples;
}

} // namespace

// -----------------------------------------------------------------------------
// Generic data preparation flow
// -----------------------------------------------------------------------------
// 1. Load raw rows from CSV and read only the fields declared in the schema.
// 2. Shuffle the rows to break ordering bias.
// 3. Reserve 80% for training and 20% for validation when enabled.
// 4. Compute per-feature normalization ranges from the training portion.
// 5. Convert cyclical values into sine/cosine pairs.
// 6. One-hot encode categorical values into numeric indicators.
// 7. Return a prepared dataset ready for neural-network training.
// -----------------------------------------------------------------------------
// prepare_data is the generic pipeline builder used by any dataset folder or CSV.
// A schema describes which columns are binary, cyclical, continuous, categorical,
// or ignored, and the same logic can be reused across many datasets.
//
// The function returns PreparedData, which contains:
//   - samples: final numeric rows ready for training
//   - feature_names: names matching each column in the final feature vector
//   - validation_start: the index where validation rows begin
PreparedData prepare_data(const std::string& csv_path,
                          const DatasetSchema& schema,
                          size_t max_samples,
                          unsigned int random_seed,
                          const FeatureSettings& settings,
                          bool use_validation_split,
                          bool require_target) {
    const auto periods = normalize_periods(schema, schema.cyclical_columns.size());
    auto raw_samples = load_raw_samples(csv_path, max_samples, schema, settings, require_target);
    std::mt19937 random_engine(random_seed);
    std::shuffle(raw_samples.begin(), raw_samples.end(), random_engine);

    const size_t validation_start = use_validation_split
        ? raw_samples.size() * 8 / 10
        : raw_samples.size();

    const auto selected_binary_names = settings.use_binary ? filter_feature_names(schema.binary_columns, settings) : std::vector<std::string>{};
    const auto selected_cyclical_names = settings.use_cyclical ? filter_feature_names(schema.cyclical_columns, settings) : std::vector<std::string>{};
    const auto selected_continuous_names = settings.use_continuous ? filter_feature_names(schema.continuous_columns, settings) : std::vector<std::string>{};
    const auto selected_categorical_names = settings.use_categorical ? filter_feature_names(schema.categorical_columns, settings) : std::vector<std::string>{};

    std::vector<double> minimums(selected_continuous_names.size(), std::numeric_limits<double>::max());
    std::vector<double> maximums(selected_continuous_names.size(), std::numeric_limits<double>::lowest());
    std::vector<std::set<std::string>> category_sets(selected_categorical_names.size());

    for (size_t row = 0; row < validation_start; ++row) {
        for (size_t column = 0; column < selected_continuous_names.size(); ++column) {
            minimums[column] = std::min(minimums[column], raw_samples[row].continuous[column]);
            maximums[column] = std::max(maximums[column], raw_samples[row].continuous[column]);
        }
        for (size_t column = 0; column < selected_categorical_names.size(); ++column) {
            category_sets[column].insert(raw_samples[row].categorical[column]);
        }
    }

    std::vector<std::vector<std::string>> categories;
    for (const auto& category_set : category_sets) {
        categories.emplace_back(category_set.begin(), category_set.end());
    }

    PreparedData prepared;
    prepared.validation_start = validation_start;
    prepared.feature_names.insert(prepared.feature_names.end(), selected_binary_names.begin(), selected_binary_names.end());
    for (size_t column = 0; column < selected_cyclical_names.size(); ++column) {
        prepared.feature_names.push_back(selected_cyclical_names[column] + "_sin");
        prepared.feature_names.push_back(selected_cyclical_names[column] + "_cos");
    }
    prepared.feature_names.insert(prepared.feature_names.end(), selected_continuous_names.begin(), selected_continuous_names.end());
    for (size_t column = 0; column < selected_categorical_names.size(); ++column) {
        for (const auto& category : categories[column]) {
            const std::string full_name = selected_categorical_names[column] + "=" + category;
            if (is_allowed_feature_name(full_name, settings)) {
                prepared.feature_names.push_back(full_name);
            }
        }
    }

    constexpr double pi = 3.14159265358979323846;
    prepared.samples.reserve(raw_samples.size());
    for (const auto& raw : raw_samples) {
        Sample sample;

        for (size_t column = 0; column < selected_binary_names.size(); ++column) {
            sample.features.push_back(raw.binary[column]);
        }

        for (size_t column = 0; column < selected_cyclical_names.size(); ++column) {
            const double angle = 2.0 * pi * raw.cyclical[column] / periods[column];
            sample.features.push_back(std::sin(angle));
            sample.features.push_back(std::cos(angle));
        }

        for (size_t column = 0; column < selected_continuous_names.size(); ++column) {
            const double range = maximums[column] - minimums[column];
            sample.features.push_back(range == 0.0
                ? 0.0
                : (raw.continuous[column] - minimums[column]) / range);
        }

        for (size_t column = 0; column < selected_categorical_names.size(); ++column) {
            for (const auto& category : categories[column]) {
                const std::string full_name = selected_categorical_names[column] + "=" + category;
                sample.features.push_back(
                    is_allowed_feature_name(full_name, settings) && raw.categorical[column] == category ? 1.0 : 0.0);
            }
        }

        sample.target = raw.target;
        prepared.samples.push_back(std::move(sample));
    }
    return prepared;
}

PreparedData prepare_railway_data(const std::string& csv_path,
                                  size_t max_samples,
                                  unsigned int random_seed,
                                  const FeatureSettings& settings,
                                  bool use_validation_split,
                                  bool require_target) {
    return prepare_data(csv_path, get_default_railway_schema(), max_samples, random_seed, settings, use_validation_split, require_target);
}

} // namespace data_prep