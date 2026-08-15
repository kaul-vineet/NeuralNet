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
// A field map is a metadata table that tells us what each raw CSV column means.
// In C++, a function like this returns a list of records. Each record stores:
//   - field name
//   - the preprocessing group it belongs to
//   - whether it is a feature, target, leakage field, or an unused identifier
// This acts like a dictionary for the model pipeline.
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

namespace {

// -----------------------------------------------------------------------------
// A vector is a dynamic array in C++. Here it stores feature names in a single
// ordered list. We group the columns into categories so the preprocessing logic
// can handle them consistently.
//
// binary_names: 0/1 flags such as is_weekend or is_overloaded
// cyclical_names: time-like values that wrap around (month, weekday, hour)
// continuous_names: numeric signals with a scale, such as distance or score
// categorical_names: text labels that are converted to one-hot indicators
const std::vector<std::string> binary_names = {
    "is_weekend", "is_night_departure", "is_peak_hour",
    "is_festival_season", "track_doubled", "is_hdn_route",
    "is_electrified", "is_circular_route", "is_monsoon_season",
    "is_fog_risk", "has_lhb_coaches", "is_rake_shared",
    "is_overloaded", "late_incoming_rake", "is_special_train"
};

const std::vector<std::string> cyclical_names = {
    "month", "day_of_week", "departure_hour"
};

const std::array<double, 3> cyclical_periods = {12.0, 7.0, 24.0};

const std::vector<std::string> continuous_names = {
    "distance_km", "num_scheduled_stops", "scheduled_travel_hours",
    "psr_count", "fog_risk_score", "zone_fog_index",
    "zone_congestion_index", "season_severity_score", "loco_age_years",
    "coach_age_years", "maintenance_score", "seat_utilisation_pct",
    "route_historical_ontime_pct"
};

const std::vector<std::string> categorical_names = {
    "train_type", "season", "zone_abbr", "source_station_category",
    "destination_station_category", "traction_type"
};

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
// Real-world CSV files can contain quoted values such as "A, B". This helper
// reads a single line and splits it on commas while respecting quote escaping.
// It turns one text row into a vector of values so the rest of the pipeline can
// index columns by name.
// -----------------------------------------------------------------------------
// parse_csv_row converts one CSV text line into a list of string columns.
//
// - std::vector<std::string> means: a dynamic list of strings
// - std::string field is the current cell being assembled
// - bool in_quotes tracks whether we are inside a quoted text field
// - if a comma appears outside quotes, it ends the current cell
// This lets us parse values like "A, B" without splitting the field incorrectly.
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
// Optional list parser
// -----------------------------------------------------------------------------
// This is used when a configuration file stores a comma-separated list of feature
// names or exclusions. The entries are trimmed and ignored if empty.
std::vector<std::string> split_csv_list(const std::string& csv) {
    std::vector<std::string> values;
    std::string value;
    std::stringstream stream(csv);
    while (std::getline(stream, value, ',')) {
        value.erase(0, value.find_first_not_of(" \t\r\n"));
        value.erase(value.find_last_not_of(" \t\r\n") + 1);
        if (!value.empty()) {
            values.push_back(value);
        }
    }
    return values;
}

// -----------------------------------------------------------------------------
// Feature gate
// -----------------------------------------------------------------------------
// We allow the project to include or exclude feature groups in a controlled way.
// This is how a user can keep all features, remove one group, or narrow the model
// to a specific subset before training begins.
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

// We map logical column names to physical indexes in the CSV. This is important
// because we want code like "is_delayed" instead of "column 27".
// -----------------------------------------------------------------------------
// column_index maps a logical column name to its numeric position in the CSV.
//
// - std::vector<std::string>& headers is the header row
// - std::string name is the column we are looking for
// - std::find returns the position of the name in the vector
// - std::distance computes its index from the start of the vector
// This is how the code can refer to "is_delayed" instead of hard-coding column 44.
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
// This function reads the raw CSV, finds the right feature columns, converts the
// data into typed numeric values, and packages each row as a RawSample. It also
// optionally insists that the target column exists, which is useful for training
// versus prediction-only runs.
// -----------------------------------------------------------------------------
// load_raw_samples reads the CSV, selects the active feature columns, and turns
// each row into a structured RawSample.
//
// - std::ifstream file opens the CSV file for reading
// - if (!file) means: if the file could not be opened, throw an error
// - while (...) reads rows until we hit max_samples
// - std::stod converts text like "1.2" into a double value
// - try/catch guards against malformed rows or missing numeric values
std::vector<RawSample> load_raw_samples(const std::string& csv_path,
                                        size_t max_samples,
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
    const auto binary_names_to_read = settings.use_binary ? filter_feature_names(binary_names, settings) : std::vector<std::string>{};
    const auto cyclical_names_to_read = settings.use_cyclical ? filter_feature_names(cyclical_names, settings) : std::vector<std::string>{};
    const auto continuous_names_to_read = settings.use_continuous ? filter_feature_names(continuous_names, settings) : std::vector<std::string>{};
    const auto categorical_names_to_read = settings.use_categorical ? filter_feature_names(categorical_names, settings) : std::vector<std::string>{};

    const auto binary_indices = column_indices(headers, binary_names_to_read);
    const auto cyclical_indices = column_indices(headers, cyclical_names_to_read);
    const auto continuous_indices = column_indices(headers, continuous_names_to_read);
    const auto categorical_indices = column_indices(headers, categorical_names_to_read);
    const bool has_target = std::find(headers.begin(), headers.end(), "is_delayed") != headers.end();
    const size_t target_index = (require_target || has_target)
        ? column_index(headers, "is_delayed")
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
// Tutorial flow for data preparation
// -----------------------------------------------------------------------------
// 1. Load raw rows from CSV and read only the configured feature groups.
// 2. Shuffle the rows to break ordering bias.
// 3. Reserve 80% for training and 20% for validation.
// 4. Compute per-feature normalisation ranges from the training portion.
// 5. Convert cyclical timestamps into sine/cosine pairs.
// 6. One-hot encode category names into numeric indicators.
// 7. Return a prepared dataset ready for neural-network training.
// -----------------------------------------------------------------------------
// prepare_railway_data is the main pipeline builder.
//
// Step 1: read raw samples
// Step 2: shuffle rows
// Step 3: split 80% train / 20% validation
// Step 4: compute feature ranges for normalization
// Step 5: convert cyclical values into sin/cos pairs
// Step 6: one-hot encode category values
// Step 7: return a flat vector of numeric features for the neural net
//
// The function returns PreparedData, which contains:
//   - samples: final numeric rows ready for training
//   - feature_names: names matching each column in the final feature vector
//   - validation_start: the index where validation rows begin
PreparedData prepare_railway_data(const std::string& csv_path,
                                  size_t max_samples,
                                  unsigned int random_seed,
                                  const FeatureSettings& settings,
                                  bool use_validation_split,
                                  bool require_target) {
    auto raw_samples = load_raw_samples(csv_path, max_samples, settings, require_target);
    // Shuffle before splitting so the validation set is not simply the last rows.
    std::mt19937 random_engine(random_seed);
    std::shuffle(raw_samples.begin(), raw_samples.end(), random_engine);

    // In this project we use an 80/20 split: first 80% train, last 20% validate.
    // This keeps the validation score honest and avoids evaluating on the same
    // rows used to train the model.
    const size_t validation_start = use_validation_split
        ? raw_samples.size() * 8 / 10
        : raw_samples.size();

    // After filtering, we know which feature groups are active for this run.
    const auto selected_binary_names = settings.use_binary ? filter_feature_names(binary_names, settings) : std::vector<std::string>{};
    const auto selected_cyclical_names = settings.use_cyclical ? filter_feature_names(cyclical_names, settings) : std::vector<std::string>{};
    const auto selected_continuous_names = settings.use_continuous ? filter_feature_names(continuous_names, settings) : std::vector<std::string>{};
    const auto selected_categorical_names = settings.use_categorical ? filter_feature_names(categorical_names, settings) : std::vector<std::string>{};

    // Continuous variables are scaled to [0, 1]. We compute min and max from the
    // training portion only, then apply the same transform to validation data.
    std::vector<double> minimums(
        selected_continuous_names.size(), std::numeric_limits<double>::max());
    std::vector<double> maximums(
        selected_continuous_names.size(), std::numeric_limits<double>::lowest());
    std::vector<std::set<std::string>> category_sets(selected_categorical_names.size());

    for (size_t row = 0; row < validation_start; ++row) {
        for (size_t column = 0; column < selected_continuous_names.size(); ++column) {
            minimums[column] = std::min(
                minimums[column], raw_samples[row].continuous[column]);
            maximums[column] = std::max(
                maximums[column], raw_samples[row].continuous[column]);
        }
        for (size_t column = 0; column < selected_categorical_names.size(); ++column) {
            category_sets[column].insert(raw_samples[row].categorical[column]);
        }
    }

    std::vector<std::vector<std::string>> categories;
    for (const auto& category_set : category_sets) {
        categories.emplace_back(category_set.begin(), category_set.end());
    }

    // The model needs a flat feature vector. We build each feature name in the same
    // order used during conversion so the input dimensions remain consistent.
    PreparedData prepared;
    prepared.validation_start = validation_start;
    prepared.feature_names.insert(
        prepared.feature_names.end(), selected_binary_names.begin(), selected_binary_names.end());
    for (const auto& name : selected_cyclical_names) {
        prepared.feature_names.push_back(name + "_sin");
        prepared.feature_names.push_back(name + "_cos");
    }
    prepared.feature_names.insert(
        prepared.feature_names.end(), selected_continuous_names.begin(), selected_continuous_names.end());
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

        // Binary flags are already numeric and keep their 0/1 meaning.
        for (size_t column = 0; column < selected_binary_names.size(); ++column) {
            sample.features.push_back(raw.binary[column]);
        }

        // Cyclical values such as month, day-of-week, and departure hour are mapped
        // to sine and cosine coordinates so the network can understand their circular
        // nature without a discontinuity at the boundary.
        for (size_t column = 0; column < selected_cyclical_names.size(); ++column) {
            const double angle = 2.0 * pi * raw.cyclical[column] / cyclical_periods[column];
            sample.features.push_back(std::sin(angle));
            sample.features.push_back(std::cos(angle));
        }

        // Continuous features are normalised to a [0, 1] range. This helps the
        // network train more stably when features have very different scales.
        for (size_t column = 0; column < selected_continuous_names.size(); ++column) {
            const double range = maximums[column] - minimums[column];
            sample.features.push_back(range == 0.0
                ? 0.0
                : (raw.continuous[column] - minimums[column]) / range);
        }

        // Categorical values are expanded one-hot-style: one indicator per category.
        // Only the categories present in the training split are kept, which stabilises
        // the feature space and keeps the network input dimension consistent.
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

} // namespace data_prep