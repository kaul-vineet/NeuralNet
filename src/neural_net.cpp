#include "data_prep.h"

#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <string>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <ctime>

/**
 * ============================================================================
 * ACTIVATION FUNCTIONS & DERIVATIVES
 * ============================================================================
 */

/**
 * Activation functions are configured per layer to make the network architecture
 * explicit and reusable across different experiments.
 *
 * A single layer can use:
 * - sigmoid: common for binary classification output
 * - relu: common for hidden layers
 * - tanh: smooth zero-centered alternative
 * - leaky_relu: keeps small negative values alive during training
 *
 * The config value is interpreted as a layer-by-layer list. For example,
 * ["relu", "relu", "sigmoid"] means:
 *   - hidden layer 1 uses ReLU
 *   - hidden layer 2 uses ReLU
 *   - output layer uses sigmoid
 */
enum class ActivationType {
    Sigmoid,
    ReLU,
    Tanh,
    LeakyReLU
};

double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

double sigmoid_derivative(double x) {
    double s = sigmoid(x);
    return s * (1.0 - s);
}

double relu(double x) {
    return x > 0.0 ? x : 0.0;
}

double relu_derivative(double x) {
    return x > 0.0 ? 1.0 : 0.0;
}

double tanh_activation(double x) {
    return std::tanh(x);
}

double tanh_derivative(double x) {
    const double t = std::tanh(x);
    return 1.0 - t * t;
}

double leaky_relu(double x) {
    return x > 0.0 ? x : 0.1 * x;
}

double leaky_relu_derivative(double x) {
    return x > 0.0 ? 1.0 : 0.1;
}

std::string activation_name(ActivationType type) {
    switch (type) {
        case ActivationType::Sigmoid: return "sigmoid";
        case ActivationType::ReLU: return "relu";
        case ActivationType::Tanh: return "tanh";
        case ActivationType::LeakyReLU: return "leaky_relu";
    }
    return "sigmoid";
}

ActivationType parse_activation_type(const std::string& name) {
    const std::string normalized = [&name]() {
        std::string result = name;
        std::transform(result.begin(), result.end(), result.begin(), [](unsigned char ch) {
            return static_cast<char>(std::tolower(ch));
        });
        return result;
    }();

    if (normalized == "sigmoid") return ActivationType::Sigmoid;
    if (normalized == "relu") return ActivationType::ReLU;
    if (normalized == "tanh") return ActivationType::Tanh;
    if (normalized == "leaky_relu" || normalized == "leakyrelu") return ActivationType::LeakyReLU;

    throw std::invalid_argument("Unsupported activation function '" + name + "'. Supported: sigmoid, relu, tanh, leaky_relu.");
}

double apply_activation(ActivationType type, double x) {
    switch (type) {
        case ActivationType::Sigmoid: return sigmoid(x);
        case ActivationType::ReLU: return relu(x);
        case ActivationType::Tanh: return tanh_activation(x);
        case ActivationType::LeakyReLU: return leaky_relu(x);
    }
    return sigmoid(x);
}

double activation_derivative(ActivationType type, double x) {
    switch (type) {
        case ActivationType::Sigmoid: return sigmoid_derivative(x);
        case ActivationType::ReLU: return relu_derivative(x);
        case ActivationType::Tanh: return tanh_derivative(x);
        case ActivationType::LeakyReLU: return leaky_relu_derivative(x);
    }
    return sigmoid_derivative(x);
}

/**
 * ============================================================================
 * TYPE ALIASES FOR LINEAR ALGEBRA STRUCTURES
 * ============================================================================
 */
using Matrix = std::vector<std::vector<double>>; // 2D matrix (rows x columns)
using Vector = std::vector<double>;              // 1D feature vector

class NeuralNetwork;

/**
 * ============================================================================
 * LAYER CLASS
 * Represents a single dense (fully connected) neural network layer.
 * ============================================================================
 */
class Layer {
public:
    int input_dim;   // Number of input features entering this layer
    int output_dim;  // Number of neurons (outputs) in this layer
    Matrix weights;  // Weight matrix of dimension [output_dim x input_dim]
    Vector biases;   // Bias vector of dimension [output_dim]
    ActivationType activation = ActivationType::Sigmoid; // Per-layer activation policy

    /**
     * @brief Constructs a Layer with Xavier/Glorot uniform weight initialization.
     * 
     * Xavier initialization samples weights uniformly from [-limit, +limit],
     * where limit = sqrt(6 / (fan_in + fan_out)).
     * This keeps the variance of activations consistent across layers and avoids
     * vanishing/exploding gradients at the start of training.
     * 
     * @param in_dim Number of incoming connections per neuron
     * @param out_dim Number of neurons in this layer
     */
    Layer(int in_dim, int out_dim, ActivationType layer_activation = ActivationType::Sigmoid)
        : input_dim(in_dim), output_dim(out_dim), activation(layer_activation) {
        weights.resize(output_dim, Vector(input_dim));
        biases.resize(output_dim, 0.0);

        // Fixed-seed Mersenne Twister pseudo-random number generator for reproducible initialization
        std::mt19937 rng(1337);
        double limit = std::sqrt(6.0 / (input_dim + output_dim));
        std::uniform_real_distribution<double> dist(-limit, limit);

        // Initialize biases to zero and weights with Xavier uniform distribution
        for (int i = 0; i < output_dim; ++i) {
            biases[i] = 0.0;
            for (int j = 0; j < input_dim; ++j) {
                weights[i][j] = dist(rng);
            }
        }
    }
};

/**
 * ============================================================================
 * NEURAL NETWORK CLASS
 * Represents a Multi-Layer Perceptron (MLP) supporting feedforward and backpropagation.
 * ============================================================================
 */
// -----------------------------------------------------------------------------
// resolve_dataset_file
//
// This helper solves one common project problem: the same code may be run from
// different directories. The function checks a few likely file locations in order:
// 1. data/<dataset>/<file>
// 2. <dataset>/<file>
// 3. legacy project folder names
//
// This keeps the project flexible without forcing every user to run from one
// exact working directory.
// -----------------------------------------------------------------------------
std::string resolve_dataset_file(const std::string& data_dir,
                                const std::string& dataset_name,
                                const std::string& file_name) {
    const std::string primary = data_dir + "/" + dataset_name + "/" + file_name;
    if (std::filesystem::exists(primary)) {
        return primary;
    }

    const std::string legacy = dataset_name + "/" + file_name;
    if (std::filesystem::exists(legacy)) {
        return legacy;
    }

    const std::string root_legacy = "legacy_reference/" + file_name;
    if (std::filesystem::exists(root_legacy)) {
        return root_legacy;
    }

    return primary;
}

std::string sanitize_run_name(const std::string& value) {
    std::string sanitized;
    sanitized.reserve(value.size());
    for (char ch : value) {
        const bool is_valid = std::isalnum(static_cast<unsigned char>(ch)) || ch == '_' || ch == '-' || ch == '.';
        sanitized.push_back(is_valid ? ch : '_');
    }
    if (sanitized.empty()) {
        return "run";
    }
    return sanitized;
}

std::string generate_run_folder_name(const std::string& project_name) {
    const auto now = std::chrono::system_clock::now();
    const auto time_t_value = std::chrono::system_clock::to_time_t(now);
    std::tm local_time{};
    localtime_s(&local_time, &time_t_value);

    std::ostringstream stream;
    stream << std::put_time(&local_time, "%Y%m%d_%H%M%S");
    stream << "_" << sanitize_run_name(project_name.empty() ? "project" : project_name);
    return stream.str();
}

std::string materialize_run_output_path(const std::string& output_path, const std::string& project_name) {
    std::filesystem::path source_path(output_path);
    std::string filename = source_path.filename().string();
    if (filename.empty()) {
        filename = "output.bin";
    }

    const std::filesystem::path run_root = std::filesystem::path(generate_run_folder_name(project_name));
    std::filesystem::create_directories(run_root);
    return (run_root / filename).string();
}

// -----------------------------------------------------------------------------
// TrainingConfig
//
// This struct holds all runtime options for the model. It is intentionally simple:
// it stores dataset paths, hyperparameters, and the mode in which the program runs.
// The object is then filled from config.json and can also be overridden by CLI args.
// -----------------------------------------------------------------------------
struct TrainingConfig {
    std::string mode = "trainval";
    std::string data_dir = "data";
    std::string dataset_name = "example_project";
    std::string train_csv = resolve_dataset_file("data", "example_project", "ir_train.csv");
    std::string test_csv = resolve_dataset_file("data", "example_project", "ir_test.csv");
    std::string target_column = "is_delayed";
    std::string excluded_group = "";
    std::string prediction_output = "predictions.csv";
    std::string report_output = "report.md";
    size_t max_samples = 10000;
    int epochs = 30;
    int batch_size = 32;
    double learning_rate = 0.5;
    int hidden_width = 16;
    int hidden_layers = 1;
    std::vector<std::string> activation_functions = {"sigmoid", "sigmoid"};
    bool debug_batches = true;
    data_prep::DatasetSchema schema = data_prep::get_default_example_schema();
};

std::string trim_json_value(const std::string& value) {
    std::string result = value;
    while (!result.empty() && (result.front() == ' ' || result.front() == '\t' || result.front() == '\n' || result.front() == '\r')) {
        result.erase(result.begin());
    }
    while (!result.empty() && (result.back() == ' ' || result.back() == '\t' || result.back() == '\n' || result.back() == '\r')) {
        result.pop_back();
    }
    return result;
}

bool json_has_key(const std::string& json_text, const std::string& key) {
    return json_text.find("\"" + key + "\"") != std::string::npos;
}

std::vector<std::string> default_activation_sequence(int hidden_layers) {
    std::vector<std::string> sequence;
    sequence.reserve(static_cast<size_t>(hidden_layers) + 1);
    for (int i = 0; i < hidden_layers; ++i) {
        sequence.push_back("sigmoid");
    }
    sequence.push_back("sigmoid");
    return sequence;
}

std::vector<std::string> normalize_activation_sequence(int hidden_layers,
                                                     const std::vector<std::string>& provided) {
    if (provided.empty()) {
        return default_activation_sequence(hidden_layers);
    }

    if (provided.size() == static_cast<size_t>(hidden_layers)) {
        std::vector<std::string> completed = provided;
        completed.push_back("sigmoid");
        return completed;
    }

    if (provided.size() != static_cast<size_t>(hidden_layers + 1)) {
        throw std::runtime_error("activation_functions must have length hidden_layers + 1. Received " +
            std::to_string(provided.size()) + " for hidden_layers=" + std::to_string(hidden_layers) + ".");
    }

    for (const auto& entry : provided) {
        parse_activation_type(entry);
    }
    return provided;
}

std::vector<ActivationType> convert_to_activation_types(const std::vector<std::string>& names) {
    std::vector<ActivationType> result;
    result.reserve(names.size());
    for (const auto& name : names) {
        result.push_back(parse_activation_type(name));
    }
    return result;
}

void validate_required_path(const std::string& path, const std::string& label) {
    if (path.empty()) {
        throw std::runtime_error("Missing value for " + label + ".");
    }
    if (!std::filesystem::exists(path)) {
        throw std::runtime_error(label + " not found: " + path);
    }
}

void validate_positive_int(const std::string& name, int value, int minimum) {
    if (value < minimum) {
        throw std::runtime_error(name + " must be >= " + std::to_string(minimum) + ", got " + std::to_string(value) + ".");
    }
}

void validate_positive_size(const std::string& name, size_t value, size_t minimum) {
    if (value < minimum) {
        throw std::runtime_error(name + " must be >= " + std::to_string(minimum) + ", got " + std::to_string(value) + ".");
    }
}

void validate_learning_rate(double value) {
    if (value <= 0.0 || value > 1.0) {
        throw std::runtime_error("learning rate must be in the range (0, 1], got " + std::to_string(value) + ".");
    }
}

std::string ascii_bar(double value, double max_value, int width = 20) {
    if (max_value <= 0.0) {
        return std::string(width, '=');
    }
    int filled = static_cast<int>((std::clamp(value / max_value, 0.0, 1.0)) * width);
    std::string bar(width, ' ');
    for (int i = 0; i < filled; ++i) {
        bar[i] = '#';
    }
    return bar;
}

std::string format_vector_preview(const std::vector<double>& values, size_t max_items = 6) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < values.size() && i < max_items; ++i) {
        if (i > 0) out << ", ";
        out << std::fixed << std::setprecision(4) << values[i];
    }
    if (values.size() > max_items) {
        out << ", ...";
    }
    out << "]";
    return out.str();
}

std::string format_vector_preview_int(const std::vector<int>& values, size_t max_items = 6) {
    std::ostringstream out;
    out << "[";
    for (size_t i = 0; i < values.size() && i < max_items; ++i) {
        if (i > 0) out << ", ";
        out << values[i];
    }
    if (values.size() > max_items) {
        out << ", ...";
    }
    out << "]";
    return out.str();
}

double compute_auc(const std::vector<double>& scores, const std::vector<int>& labels) {
    if (scores.size() != labels.size() || scores.empty()) {
        return 0.5;
    }

    std::vector<std::pair<double, int>> ranked;
    ranked.reserve(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) {
        ranked.emplace_back(scores[i], labels[i]);
    }

    std::sort(ranked.begin(), ranked.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.first < rhs.first;
    });

    int positives = 0;
    int negatives = 0;
    for (const auto& entry : labels) {
        if (entry == 1) ++positives;
        else ++negatives;
    }

    if (positives == 0 || negatives == 0) {
        return 0.5;
    }

    double rank_sum = 0.0;
    size_t index = 0;
    while (index < ranked.size()) {
        size_t end = index + 1;
        while (end < ranked.size() && ranked[end].first == ranked[index].first) {
            ++end;
        }

        const double average_rank = static_cast<double>(index + 1 + end) / 2.0;
        for (size_t i = index; i < end; ++i) {
            if (ranked[i].second == 1) {
                rank_sum += average_rank;
            }
        }
        index = end;
    }

    return (rank_sum - static_cast<double>(positives) * (positives + 1.0) / 2.0) /
           (static_cast<double>(positives) * static_cast<double>(negatives));
}

void print_confusion_matrix(size_t tp, size_t tn, size_t fp, size_t fn) {
    std::cout << "  +----------------------------+\n";
    std::cout << "  |        Confusion Matrix    |\n";
    std::cout << "  +----------------------------+\n";
    std::cout << "  |            Pred 0   Pred 1 |\n";
    std::cout << "  | Actual 0 | " << std::setw(6) << tn << " | " << std::setw(6) << fp << " |\n";
    std::cout << "  | Actual 1 | " << std::setw(6) << fn << " | " << std::setw(6) << tp << " |\n";
    std::cout << "  +----------------------------+\n";
}

double compute_accuracy_for_batch(const NeuralNetwork& nn, const std::vector<data_prep::Sample>& batch);
double compute_auc_for_batch(const NeuralNetwork& nn, const std::vector<data_prep::Sample>& batch);
double compute_auc_for_dataset(const NeuralNetwork& nn,
                              const std::vector<data_prep::Sample>& samples,
                              size_t start_index = 0);

void print_batch_analysis(const NeuralNetwork& nn,
                         const std::vector<data_prep::Sample>& batch,
                         int epoch,
                         size_t batch_index,
                         bool enabled);

std::string extract_json_value(const std::string& json_text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto start = json_text.find(needle);
    if (start == std::string::npos) {
        return "";
    }

    const auto colon = json_text.find(':', start + needle.size());
    if (colon == std::string::npos) {
        return "";
    }

    size_t value_pos = colon + 1;
    while (value_pos < json_text.size() &&
           (json_text[value_pos] == ' ' || json_text[value_pos] == '\t' || json_text[value_pos] == '\n' || json_text[value_pos] == '\r')) {
        ++value_pos;
    }

    if (value_pos >= json_text.size()) {
        return "";
    }

    if (json_text[value_pos] == '"') {
        ++value_pos;
        size_t end = value_pos;
        while (end < json_text.size()) {
            if (json_text[end] == '\\' && end + 1 < json_text.size()) {
                end += 2;
                continue;
            }
            if (json_text[end] == '"') {
                break;
            }
            ++end;
        }
        if (end >= json_text.size()) {
            return "";
        }
        return json_text.substr(value_pos, end - value_pos);
    }

    size_t end = value_pos;
    while (end < json_text.size() && json_text[end] != ',' && json_text[end] != '}') {
        ++end;
    }
    return trim_json_value(json_text.substr(value_pos, end - value_pos));
}

std::vector<std::string> extract_json_string_array(const std::string& json_text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto start = json_text.find(needle);
    if (start == std::string::npos) {
        return {};
    }

    const auto bracket = json_text.find('[', start + needle.size());
    if (bracket == std::string::npos) {
        return {};
    }

    std::vector<std::string> values;
    size_t index = bracket + 1;
    while (index < json_text.size()) {
        while (index < json_text.size() && (json_text[index] == ' ' || json_text[index] == '\t' || json_text[index] == '\n' || json_text[index] == '\r')) {
            ++index;
        }
        if (index >= json_text.size() || json_text[index] == ']') {
            break;
        }
        if (json_text[index] == '"') {
            ++index;
            size_t value_start = index;
            while (index < json_text.size()) {
                if (json_text[index] == '\\' && index + 1 < json_text.size()) {
                    index += 2;
                    continue;
                }
                if (json_text[index] == '"') {
                    break;
                }
                ++index;
            }
            values.emplace_back(json_text.substr(value_start, index - value_start));
            if (index < json_text.size() && json_text[index] == '"') {
                ++index;
            }
        }
        while (index < json_text.size() && json_text[index] != ',' && json_text[index] != ']') {
            ++index;
        }
        if (index < json_text.size() && json_text[index] == ',') {
            ++index;
        }
    }
    return values;
}

std::vector<double> extract_json_double_array(const std::string& json_text, const std::string& key) {
    const std::string needle = "\"" + key + "\"";
    const auto start = json_text.find(needle);
    if (start == std::string::npos) {
        return {};
    }

    const auto bracket = json_text.find('[', start + needle.size());
    if (bracket == std::string::npos) {
        return {};
    }

    std::vector<double> values;
    size_t index = bracket + 1;
    while (index < json_text.size()) {
        while (index < json_text.size() && (json_text[index] == ' ' || json_text[index] == '\t' || json_text[index] == '\n' || json_text[index] == '\r')) {
            ++index;
        }
        if (index >= json_text.size() || json_text[index] == ']') {
            break;
        }
        size_t value_start = index;
        while (index < json_text.size() && json_text[index] != ',' && json_text[index] != ']') {
            ++index;
        }
        const std::string value = trim_json_value(json_text.substr(value_start, index - value_start));
        if (!value.empty()) {
            values.push_back(std::stod(value));
        }
        if (index < json_text.size() && json_text[index] == ',') {
            ++index;
        }
    }
    return values;
}

// -----------------------------------------------------------------------------
// apply_json_config
//
// The configuration file is the project’s main user interface for experiment setup.
// Instead of hardcoding values in C++, we read them from JSON and assign them into
// the runtime configuration object. This keeps the workflow reproducible and easy to
// adjust for different datasets or experiments.
// -----------------------------------------------------------------------------
void apply_json_config(const std::string& config_path, TrainingConfig& config) {
    std::ifstream file(config_path);
    if (!file) {
        throw std::runtime_error("Could not open config file: " + config_path);
    }

    std::stringstream buffer;
    buffer << file.rdbuf();
    const std::string json_text = buffer.str();
    if (json_text.empty()) {
        throw std::runtime_error("Config file is empty: " + config_path);
    }

    config.schema = data_prep::DatasetSchema();

    const std::string mode_value = extract_json_value(json_text, "mode");
    if (!mode_value.empty()) {
        config.mode = mode_value;
    }

    const std::string data_dir_value = extract_json_value(json_text, "data_dir");
    if (!data_dir_value.empty()) {
        config.data_dir = data_dir_value;
    }

    const std::string dataset_name_value = extract_json_value(json_text, "dataset_name");
    if (!dataset_name_value.empty()) {
        config.dataset_name = dataset_name_value;
    }

    const std::string target_value = extract_json_value(json_text, "target_column");
    if (!target_value.empty()) {
        config.target_column = target_value;
        config.schema.target_column = target_value;
    }

    if (json_has_key(json_text, "binary_columns")) {
        config.schema.binary_columns = extract_json_string_array(json_text, "binary_columns");
    }
    if (json_has_key(json_text, "cyclical_columns")) {
        config.schema.cyclical_columns = extract_json_string_array(json_text, "cyclical_columns");
    }
    if (json_has_key(json_text, "continuous_columns")) {
        config.schema.continuous_columns = extract_json_string_array(json_text, "continuous_columns");
    }
    if (json_has_key(json_text, "categorical_columns")) {
        config.schema.categorical_columns = extract_json_string_array(json_text, "categorical_columns");
    }
    if (json_has_key(json_text, "ignore_columns")) {
        config.schema.ignore_columns = extract_json_string_array(json_text, "ignore_columns");
    }
    if (json_has_key(json_text, "cyclical_periods")) {
        config.schema.cyclical_periods = extract_json_double_array(json_text, "cyclical_periods");
    }

    const std::string train_value = extract_json_value(json_text, "train_csv");
    if (!train_value.empty()) {
        config.train_csv = train_value;
    }

    const std::string test_value = extract_json_value(json_text, "test_csv");
    if (!test_value.empty()) {
        config.test_csv = test_value;
    }

    const std::string max_samples_value = extract_json_value(json_text, "max_samples");
    if (!max_samples_value.empty()) {
        config.max_samples = static_cast<size_t>(std::stoull(max_samples_value));
    }

    const std::string epochs_value = extract_json_value(json_text, "epochs");
    if (!epochs_value.empty()) {
        config.epochs = std::stoi(epochs_value);
    }

    const std::string batch_size_value = extract_json_value(json_text, "batch_size");
    if (!batch_size_value.empty()) {
        config.batch_size = std::stoi(batch_size_value);
    }

    const std::string lr_value = extract_json_value(json_text, "lr");
    if (!lr_value.empty()) {
        config.learning_rate = std::stod(lr_value);
    }

    const std::string hidden_width_value = extract_json_value(json_text, "hidden_width");
    if (!hidden_width_value.empty()) {
        config.hidden_width = std::stoi(hidden_width_value);
    }

    const std::string hidden_layers_value = extract_json_value(json_text, "hidden_layers");
    if (!hidden_layers_value.empty()) {
        config.hidden_layers = std::stoi(hidden_layers_value);
    }

    if (json_has_key(json_text, "activation_functions")) {
        config.activation_functions = extract_json_string_array(json_text, "activation_functions");
    }

    const std::string excluded_value = extract_json_value(json_text, "excluded_group");
    if (!excluded_value.empty()) {
        config.excluded_group = excluded_value;
    }

    const std::string prediction_output_value = extract_json_value(json_text, "prediction_output");
    if (!prediction_output_value.empty()) {
        config.prediction_output = prediction_output_value;
    }

    const std::string report_output_value = extract_json_value(json_text, "report_output");
    if (!report_output_value.empty()) {
        config.report_output = report_output_value;
    }

    if (config.report_output.empty()) {
        config.report_output = "report.md";
    }

    if (config.train_csv.empty()) {
        config.train_csv = resolve_dataset_file(config.data_dir, config.dataset_name, "ir_train.csv");
    }
    if (config.test_csv.empty()) {
        config.test_csv = resolve_dataset_file(config.data_dir, config.dataset_name, "ir_test.csv");
    }

    if (config.mode != "trainval" && config.mode != "test" && config.mode != "predict") {
        throw std::runtime_error("Unsupported mode '" + config.mode + "'. Allowed modes: trainval, test, predict.");
    }

    if (config.train_csv.empty()) {
        throw std::runtime_error("No train CSV configured. Check config.json or pass --train.");
    }
    if (config.test_csv.empty()) {
        throw std::runtime_error("No test CSV configured. Check config.json or pass --test.");
    }

    validate_required_path(config.train_csv, "Train CSV");
    if (config.mode != "predict") {
        validate_required_path(config.test_csv, "Test CSV");
    }

    validate_positive_int("epochs", config.epochs, 1);
    validate_positive_int("batch_size", config.batch_size, 1);
    validate_positive_int("hidden_width", config.hidden_width, 1);
    validate_positive_int("hidden_layers", config.hidden_layers, 1);
    config.activation_functions = normalize_activation_sequence(config.hidden_layers, config.activation_functions);
    validate_learning_rate(config.learning_rate);
    validate_positive_size("max_samples", config.max_samples, 1);

    config.prediction_output = materialize_run_output_path(config.prediction_output, config.dataset_name);
    config.report_output = materialize_run_output_path(config.report_output, config.dataset_name);
}

// JSON-like config usage:
// TrainingConfig config {
//     "trainval",
//     "indian-railways-predict-train-delay/ir_train.csv",
//     "indian-railways-predict-train-delay/ir_test.csv",
//     "",
//     "predictions.csv",
//     10000,
//     30,
//     32,
//     0.5,
//     16,
//     1
// };

// -----------------------------------------------------------------------------
// NeuralNetwork
//
// This is the main model object. It contains a sequence of dense layers, each of
// which learns a linear transform followed by a sigmoid activation. The model is a
// feedforward neural network used for binary classification.
// -----------------------------------------------------------------------------
class NeuralNetwork {
private:
    std::vector<Layer> layers; // Sequence of connected dense layers
    std::vector<ActivationType> layer_activations;

public:
    size_t get_hidden_layer_count() const {
        return layers.size();
    }

    std::vector<ActivationType> get_activation_sequence() const {
        return layer_activations;
    }

    /**
     * @brief Constructs a Multi-Layer Perceptron given a network topology.
     * 
     * @param topology Vector defining node counts per layer, e.g., {2, 4, 1}
     *                 means 2 inputs, 1 hidden layer with 4 nodes, 1 output node.
     */
    NeuralNetwork(const std::vector<int>& topology,
                  const std::vector<ActivationType>& activations = {}) {
        if (topology.empty()) {
            throw std::invalid_argument("Network topology cannot be empty.");
        }

        const std::vector<ActivationType> resolved = activations.empty()
            ? std::vector<ActivationType>(topology.size() - 1, ActivationType::Sigmoid)
            : activations;

        if (resolved.size() != topology.size() - 1) {
            throw std::invalid_argument("activation_functions length must equal topology size - 1. Expected " +
                std::to_string(topology.size() - 1) + ", got " + std::to_string(resolved.size()) + ".");
        }

        layer_activations = resolved;
        for (size_t i = 0; i < topology.size() - 1; ++i) {
            if (topology[i] <= 0 || topology[i + 1] <= 0) {
                throw std::invalid_argument("All topology dimensions must be positive. Received invalid network shape.");
            }
            layers.emplace_back(topology[i], topology[i + 1], resolved[i]);
        }
    }

    /**
     * @brief Performs a Forward Pass through all layers.
     * Computes z = W * x + b and a = sigmoid(z) for each layer sequentially.
     * 
     * @param input Input vector for the network [input_dim]
     * @return std::vector<Vector> Activations at every layer index 0..L
     *         where index 0 is the raw input vector itself.
     */
    // -------------------------------------------------------------------------
    // forward
    //
    // A forward pass computes the activations layer by layer. For each neuron we do:
    //   z = W * x + b
    //   a = sigmoid(z)
    //
    // This is the prediction path: the input vector flows through the network and
    // eventually produces a probability-like output in the final layer.
    // -------------------------------------------------------------------------
    struct ForwardResult {
        std::vector<Vector> activations;
        std::vector<Vector> logits;
    };

    ForwardResult forward_with_logits(const Vector& input) const {
        if (layers.empty()) {
            throw std::runtime_error("Cannot forward-propagate: network has no layers.");
        }
        if (static_cast<int>(input.size()) != layers.front().input_dim) {
            throw std::runtime_error("Input dimension mismatch: expected " + std::to_string(layers.front().input_dim) +
                " features, got " + std::to_string(input.size()) + ".");
        }

        ForwardResult result;
        result.activations.push_back(input);
        result.logits.push_back(input);

        Vector current = input;
        for (size_t layer_index = 0; layer_index < layers.size(); ++layer_index) {
            const auto& layer = layers[layer_index];
            if (static_cast<int>(current.size()) != layer.input_dim) {
                throw std::runtime_error("Layer input mismatch: expected " + std::to_string(layer.input_dim) +
                    " values, got " + std::to_string(current.size()) + ".");
            }
            Vector next(layer.output_dim, 0.0);
            Vector z_values(layer.output_dim, 0.0);
            for (int i = 0; i < layer.output_dim; ++i) {
                double z = layer.biases[i];
                for (int j = 0; j < layer.input_dim; ++j) {
                    z += layer.weights[i][j] * current[j];
                }
                z_values[i] = z;
                next[i] = apply_activation(layer.activation, z);
            }
            result.activations.push_back(next);
            result.logits.push_back(z_values);
            current = next;
        }

        return result;
    }

    std::vector<Vector> forward(const Vector& input) const {
        return forward_with_logits(input).activations;
    }

    /**
     * @brief Predicts output for a single input vector.
     * 
     * @param input Input vector
     * @return Vector Output activations of the final layer
     */
    Vector predict(const Vector& input) const {
        return forward(input).back();
    }

    // -------------------------------------------------------------------------
    // export_layer_weights / export_layer_biases
    //
    // These helpers turn the trained network into a portable JSON artifact. The
    // export is meant to preserve the exact learned parameters and the feature order
    // so the model can be inspected or reused later.
    // -------------------------------------------------------------------------
    std::vector<std::vector<double>> export_layer_weights() const {
        std::vector<std::vector<double>> exported;
        exported.reserve(layers.size());
        for (const auto& layer : layers) {
            std::vector<double> flat;
            flat.reserve(static_cast<size_t>(layer.output_dim) * static_cast<size_t>(layer.input_dim));
            for (int i = 0; i < layer.output_dim; ++i) {
                for (int j = 0; j < layer.input_dim; ++j) {
                    flat.push_back(layer.weights[i][j]);
                }
            }
            exported.push_back(flat);
        }
        return exported;
    }

    std::vector<std::vector<double>> export_layer_biases() const {
        std::vector<std::vector<double>> exported;
        exported.reserve(layers.size());
        for (const auto& layer : layers) {
            exported.push_back(layer.biases);
        }
        return exported;
    }

    // -------------------------------------------------------------------------
    // export_model
    //
    // This writes the model to disk in a machine-readable JSON format. It includes:
    // - the target column name
    // - the source CSV used
    // - training metadata
    // - feature names in order
    // - weight and bias matrices for each layer
    //
    // This is important because a model without feature metadata is hard to explain
    // and hard to reuse correctly on new data.
    // -------------------------------------------------------------------------
    void export_model(const std::string& output_path,
                      const std::vector<std::string>& feature_names,
                      const std::string& target_name,
                      const std::string& source_csv,
                      const std::string& excluded_group,
                      int epochs,
                      int hidden_width,
                      int hidden_layers,
                      double learning_rate,
                      const std::vector<std::string>& activation_functions = {}) const {
        const auto weights = export_layer_weights();
        const auto biases = export_layer_biases();
        std::vector<int> topology;
        topology.reserve(layers.size() + 1);
        topology.push_back(layers.empty() ? 0 : layers.front().input_dim);
        for (const auto& layer : layers) {
            topology.push_back(layer.output_dim);
        }

        std::ofstream out(output_path);
        if (!out) {
            throw std::runtime_error("Could not open model export file: " + output_path);
        }

        auto escape_json = [](const std::string& value) {
            std::string escaped;
            for (char ch : value) {
                switch (ch) {
                    case '\\': escaped += "\\\\"; break;
                    case '"': escaped += "\\\""; break;
                    case '\n': escaped += "\\n"; break;
                    case '\r': escaped += "\\r"; break;
                    case '\t': escaped += "\\t"; break;
                    default: escaped += ch; break;
                }
            }
            return escaped;
        };

        out << "{\n";
        out << "  \"target_name\": \"" << escape_json(target_name) << "\",\n";
        out << "  \"source_csv\": \"" << escape_json(source_csv) << "\",\n";
        out << "  \"excluded_group\": \"" << escape_json(excluded_group) << "\",\n";
        out << "  \"epochs\": " << epochs << ",\n";
        out << "  \"learning_rate\": " << std::setprecision(10) << learning_rate << ",\n";
        out << "  \"hidden_width\": " << hidden_width << ",\n";
        out << "  \"hidden_layers\": " << hidden_layers << ",\n";
        out << "  \"activation_functions\": [";
        if (activation_functions.empty()) {
            std::vector<std::string> default_names = default_activation_sequence(hidden_layers);
            for (size_t i = 0; i < default_names.size(); ++i) {
                if (i > 0) out << ", ";
                out << "\"" << default_names[i] << "\"";
            }
        } else {
            for (size_t i = 0; i < activation_functions.size(); ++i) {
                if (i > 0) out << ", ";
                out << "\"" << activation_functions[i] << "\"";
            }
        }
        out << "],\n";
        out << "  \"topology\": [";
        for (size_t i = 0; i < topology.size(); ++i) {
            if (i > 0) out << ", ";
            out << topology[i];
        }
        out << "],\n";
        out << "  \"feature_names\": [\n";
        for (size_t i = 0; i < feature_names.size(); ++i) {
            out << "    \"" << escape_json(feature_names[i]) << "\"";
            if (i + 1 < feature_names.size()) out << ",";
            out << "\n";
        }
        out << "  ],\n";
        out << "  \"weights\": [\n";
        for (size_t layer_index = 0; layer_index < weights.size(); ++layer_index) {
            out << "    [";
            for (size_t j = 0; j < weights[layer_index].size(); ++j) {
                if (j > 0) out << ", ";
                out << std::setprecision(15) << weights[layer_index][j];
            }
            out << "]";
            if (layer_index + 1 < weights.size()) out << ",";
            out << "\n";
        }
        out << "  ],\n";
        out << "  \"biases\": [\n";
        for (size_t layer_index = 0; layer_index < biases.size(); ++layer_index) {
            out << "    [";
            for (size_t j = 0; j < biases[layer_index].size(); ++j) {
                if (j > 0) out << ", ";
                out << std::setprecision(15) << biases[layer_index][j];
            }
            out << "]";
            if (layer_index + 1 < biases.size()) out << ",";
            out << "\n";
        }
        out << "  ]\n";
        out << "}\n";
        out.close();
    }

    /**
     * @brief Trains the network on a single sample using Backpropagation and Stochastic Gradient Descent.
     * 
     * Mathematics:
     * 1. Loss function (Mean Squared Error per sample):
     *    Loss = 0.5 * sum_i (a_i^L - y_i)^2
     * 
     * 2. Output layer delta (error gradient w.r.t. pre-activation z^L):
     *    delta_i^L = (a_i^L - y_i) * a_i^L * (1 - a_i^L)
     * 
     * 3. Hidden layer delta backpropagation:
     *    delta_i^l = (sum_j W_ji^{l+1} * delta_j^{l+1}) * a_i^l * (1 - a_i^l)
     * 
     * 4. Parameter Updates (SGD):
     *    W_ij^l = W_ij^l - learning_rate * (delta_i^l * a_j^{l-1})
     *    b_i^l  = b_i^l  - learning_rate * delta_i^l
     * 
     * @param input Input sample vector
     * @param target Ground truth target vector
     * @param learning_rate Step size for gradient descent (eta)
     * @return double Calculated sample loss (MSE)
     */
    // -------------------------------------------------------------------------
    // train_sample
    //
    // This is the learning step. It performs one forward pass, computes an error,
    // propagates that error backward through the network, and updates the weights.
    // In other words, it is the core mechanism by which the model learns from data.
    // -------------------------------------------------------------------------
    double train_sample(const Vector& input, const Vector& target, double learning_rate) {
        if (learning_rate <= 0.0 || learning_rate > 1.0) {
            throw std::invalid_argument("learning_rate must be in the range (0, 1].");
        }
        if (input.size() != static_cast<size_t>(layers.front().input_dim)) {
            throw std::runtime_error("Training input size mismatch: expected " + std::to_string(layers.front().input_dim) +
                " features, got " + std::to_string(input.size()) + ".");
        }
        if (target.size() != static_cast<size_t>(layers.back().output_dim)) {
            throw std::runtime_error("Target size mismatch: expected " + std::to_string(layers.back().output_dim) +
                " outputs, got " + std::to_string(target.size()) + ".");
        }

        const auto forward_result = forward_with_logits(input);
        const auto& activations = forward_result.activations;
        const auto& logits = forward_result.logits;
        int num_layers = layers.size();

        std::vector<Vector> deltas(num_layers);

        const auto& output = activations.back();
        deltas.back().resize(layers.back().output_dim);
        double sample_loss = 0.0;

        for (int i = 0; i < layers.back().output_dim; ++i) {
            double error = output[i] - target[i];
            sample_loss += 0.5 * error * error;
            deltas.back()[i] = error * activation_derivative(layers.back().activation, logits.back()[i]);
        }

        for (int l = num_layers - 2; l >= 0; --l) {
            deltas[l].resize(layers[l].output_dim);
            for (int i = 0; i < layers[l].output_dim; ++i) {
                double error = 0.0;
                for (int j = 0; j < layers[l + 1].output_dim; ++j) {
                    error += layers[l + 1].weights[j][i] * deltas[l + 1][j];
                }
                deltas[l][i] = error * activation_derivative(layers[l].activation, logits[l + 1][i]);
            }
        }

        for (int l = 0; l < num_layers; ++l) {
            for (int i = 0; i < layers[l].output_dim; ++i) {
                for (int j = 0; j < layers[l].input_dim; ++j) {
                    double grad = deltas[l][i] * activations[l][j];
                    layers[l].weights[i][j] -= learning_rate * grad;
                }
                layers[l].biases[i] -= learning_rate * deltas[l][i];
            }
        }

        return sample_loss;
    }
};

double compute_accuracy_for_batch(const NeuralNetwork& nn, const std::vector<data_prep::Sample>& batch) {
    if (batch.empty()) {
        return 0.0;
    }

    size_t correct = 0;
    for (const auto& sample : batch) {
        const bool prediction = nn.predict(sample.features)[0] >= 0.5;
        const bool target = sample.target >= 0.5;
        correct += prediction == target;
    }

    return static_cast<double>(correct) / static_cast<double>(batch.size());
}

double compute_auc_for_batch(const NeuralNetwork& nn, const std::vector<data_prep::Sample>& batch) {
    if (batch.empty()) {
        return 0.5;
    }

    std::vector<double> scores;
    std::vector<int> labels;
    scores.reserve(batch.size());
    labels.reserve(batch.size());

    for (const auto& sample : batch) {
        scores.push_back(nn.predict(sample.features)[0]);
        labels.push_back(sample.target >= 0.5 ? 1 : 0);
    }

    return compute_auc(scores, labels);
}

double compute_auc_for_dataset(const NeuralNetwork& nn,
                              const std::vector<data_prep::Sample>& samples,
                              size_t start_index) {
    if (samples.empty() || start_index >= samples.size()) {
        return 0.5;
    }

    std::vector<double> scores;
    std::vector<int> labels;
    scores.reserve(samples.size() - start_index);
    labels.reserve(samples.size() - start_index);

    for (size_t i = start_index; i < samples.size(); ++i) {
        scores.push_back(nn.predict(samples[i].features)[0]);
        labels.push_back(samples[i].target >= 0.5 ? 1 : 0);
    }

    return compute_auc(scores, labels);
}

std::string build_batch_markdown_section(const NeuralNetwork& nn,
                                       const std::vector<data_prep::Sample>& batch,
                                       int epoch,
                                       size_t batch_index) {
    if (batch.empty()) {
        return "";
    }

    std::ostringstream report;
    report << "### Epoch " << epoch << " | Batch " << batch_index << "\n\n";

    std::vector<double> probabilities;
    std::vector<int> labels;
    std::vector<double> sample_losses;
    std::vector<std::vector<double>> layer_summaries;
    const size_t hidden_layers = nn.get_hidden_layer_count();
    if (hidden_layers > 0) {
        layer_summaries.resize(hidden_layers);
    }

    for (const auto& sample : batch) {
        const auto activations = nn.forward(sample.features);
        const double prob = activations.back()[0];
        const int actual = sample.target >= 0.5 ? 1 : 0;
        const double loss = 0.5 * (prob - sample.target) * (prob - sample.target);
        probabilities.push_back(prob);
        labels.push_back(actual);
        sample_losses.push_back(loss);

        for (size_t layer_index = 1; layer_index < activations.size(); ++layer_index) {
            if (layer_index - 1 < layer_summaries.size()) {
                layer_summaries[layer_index - 1].insert(layer_summaries[layer_index - 1].end(),
                                                        activations[layer_index].begin(),
                                                        activations[layer_index].end());
            }
        }
    }

    size_t tp = 0, tn = 0, fp = 0, fn = 0;
    for (size_t i = 0; i < probabilities.size(); ++i) {
        const bool predicted = probabilities[i] >= 0.5;
        const bool target = labels[i] == 1;
        if (predicted && target) ++tp;
        if (!predicted && !target) ++tn;
        if (predicted && !target) ++fp;
        if (!predicted && target) ++fn;
    }

    const double batch_accuracy = static_cast<double>(tp + tn) / static_cast<double>(probabilities.size());
    const double batch_precision = (tp + fp == 0) ? 0.0 : static_cast<double>(tp) / static_cast<double>(tp + fp);
    const double batch_recall = (tp + fn == 0) ? 0.0 : static_cast<double>(tp) / static_cast<double>(tp + fn);
    const double batch_auc = compute_auc(probabilities, labels);
    const double batch_loss = std::accumulate(sample_losses.begin(), sample_losses.end(), 0.0) / static_cast<double>(sample_losses.size());

    report << "- Loss: " << std::fixed << std::setprecision(6) << batch_loss << "\n";
    report << "- Accuracy: " << std::fixed << std::setprecision(4) << batch_accuracy << "\n";
    report << "- Precision: " << std::fixed << std::setprecision(4) << batch_precision << "\n";
    report << "- Recall: " << std::fixed << std::setprecision(4) << batch_recall << "\n";
    report << "- AUC: " << std::fixed << std::setprecision(4) << batch_auc << "\n\n";

    report << "#### Input snapshot (first 5 rows)\n";
    for (size_t i = 0; i < std::min<size_t>(batch.size(), 5); ++i) {
        const auto activations = nn.forward(batch[i].features);
        report << "- Row " << i << " | input=" << format_vector_preview(batch[i].features, 8)
               << " | target=" << batch[i].target
               << " | final_output=" << std::fixed << std::setprecision(4) << activations.back()[0]
               << " | prob=" << probabilities[i]
               << " | loss=" << sample_losses[i] << "\n";
        for (size_t layer_index = 1; layer_index < activations.size(); ++layer_index) {
            report << "  - Layer " << layer_index << " output=" << format_vector_preview(activations[layer_index], 8) << "\n";
        }
    }
    report << "\n";

    report << "#### Hidden layer summary\n";
    for (size_t layer_index = 0; layer_index < layer_summaries.size(); ++layer_index) {
        std::vector<double> layer_values = layer_summaries[layer_index];
        std::vector<double> mean_values;
        mean_values.reserve(batch.size());
        for (size_t row = 0; row < batch.size(); ++row) {
            const size_t offset = row * (layer_values.size() / batch.size());
            std::vector<double> row_values(layer_values.begin() + static_cast<std::ptrdiff_t>(offset),
                                          layer_values.begin() + static_cast<std::ptrdiff_t>(offset + (layer_values.size() / batch.size())));
            double row_mean = 0.0;
            for (double value : row_values) {
                row_mean += value;
            }
            mean_values.push_back(row_mean / static_cast<double>(row_values.size()));
        }
        report << "- Layer " << (layer_index + 1) << " mean activation=" << format_vector_preview(mean_values, 5) << "\n";
    }
    report << "\n";

    report << "#### Final batch output\n";
    report << "- Probabilities: " << format_vector_preview(probabilities, 12) << "\n";
    report << "- Predicted labels: " << format_vector_preview_int(std::vector<int>(probabilities.begin(), probabilities.end()), 12) << "\n";
    report << "\n";

    report << "#### Loss graph (per-sample)\n";
    double max_sample_loss = *std::max_element(sample_losses.begin(), sample_losses.end());
    max_sample_loss = std::max(max_sample_loss, 1e-6);
    for (size_t i = 0; i < sample_losses.size(); ++i) {
        report << "- [" << std::setw(2) << i << "] " << ascii_bar(sample_losses[i], max_sample_loss, 20)
               << " loss=" << std::fixed << std::setprecision(4) << sample_losses[i] << "\n";
    }
    report << "\n";

    report << "#### Confusion matrix\n";
    report << "```text\n";
    report << "             Pred 0   Pred 1\n";
    report << "Actual 0      " << tn << "      " << fp << "\n";
    report << "Actual 1      " << fn << "      " << tp << "\n";
    report << "```\n\n";

    return report.str();
}

void write_run_report(const TrainingConfig& config,
                      const std::string& run_folder,
                      const std::vector<std::string>& batch_summary_lines,
                      const std::vector<std::string>& batch_detail_sections,
                      size_t train_rows,
                      size_t validation_rows,
                      size_t feature_count,
                      double accuracy,
                      double precision,
                      double recall,
                      double auc,
                      const std::string& extra_summary = "") {
    std::ofstream out(config.report_output);
    if (!out) {
        throw std::runtime_error("Could not open report output file: " + config.report_output);
    }

    const auto format_activation_list = [](const std::vector<std::string>& values) {
        std::ostringstream s;
        s << "[";
        for (size_t i = 0; i < values.size(); ++i) {
            if (i > 0) s << ", ";
            s << values[i];
        }
        s << "]";
        return s.str();
    };

    out << "# Run Summary\n\n";
    out << "## Run metadata\n";
    out << "- Run folder: " << run_folder << "\n";
    out << "- Mode: " << config.mode << "\n";
    out << "- Dataset: " << config.dataset_name << "\n";
    out << "- Train CSV: " << config.train_csv << "\n";
    out << "- Test CSV: " << config.test_csv << "\n";
    out << "- Target column: " << config.target_column << "\n";
    out << "- Feature count: " << feature_count << "\n";
    out << "- Train rows: " << train_rows << "\n";
    out << "- Validation rows: " << validation_rows << "\n";
    out << "- Epochs: " << config.epochs << "\n";
    out << "- Batch size: " << config.batch_size << "\n";
    out << "- Learning rate: " << std::fixed << std::setprecision(6) << config.learning_rate << "\n";
    out << "- Hidden layers: " << config.hidden_layers << "\n";
    out << "- Hidden width: " << config.hidden_width << "\n";
    out << "- Activations: " << format_activation_list(config.activation_functions) << "\n\n";

    out << "## Validation metrics\n";
    out << "- Accuracy: " << std::fixed << std::setprecision(4) << accuracy << "\n";
    out << "- Precision: " << std::fixed << std::setprecision(4) << precision << "\n";
    out << "- Recall: " << std::fixed << std::setprecision(4) << recall << "\n";
    out << "- AUC: " << std::fixed << std::setprecision(4) << auc << "\n\n";

    if (!extra_summary.empty()) {
        out << "## Notes\n";
        out << extra_summary << "\n\n";
    }

    if (batch_summary_lines.empty()) {
        out << "## Batch summary\n";
        out << "- No batch summaries recorded.\n\n";
    } else {
        out << "## Batch summary\n";
        for (const auto& line : batch_summary_lines) {
            out << "- " << line << "\n";
        }
        out << "\n";
    }

    out << "## Detailed batch diagnostics\n\n";
    if (batch_detail_sections.empty()) {
        out << "No per-batch diagnostics were captured.\n";
    } else {
        for (const auto& section : batch_detail_sections) {
            if (!section.empty()) {
                out << section << "\n\n";
            }
        }
    }
    out << "\n";
}

void print_batch_analysis(const NeuralNetwork& nn,
                         const std::vector<data_prep::Sample>& batch,
                         int epoch,
                         size_t batch_index,
                         bool enabled) {
    if (!enabled || batch.empty()) {
        return;
    }

    std::vector<double> probabilities;
    std::vector<int> labels;
    std::vector<double> sample_losses;
    std::vector<std::vector<double>> layer_summaries;

    const size_t hidden_layers = nn.get_hidden_layer_count();
    if (hidden_layers > 0) {
        layer_summaries.resize(hidden_layers);
    }

    for (const auto& sample : batch) {
        const auto activations = nn.forward(sample.features);
        const double prob = activations.back()[0];
        const int actual = sample.target >= 0.5 ? 1 : 0;
        const double loss = 0.5 * (prob - sample.target) * (prob - sample.target);
        probabilities.push_back(prob);
        labels.push_back(actual);
        sample_losses.push_back(loss);

        for (size_t layer_index = 1; layer_index < activations.size(); ++layer_index) {
            if (layer_index - 1 >= layer_summaries.size()) {
                break;
            }
            layer_summaries[layer_index - 1].insert(layer_summaries[layer_index - 1].end(),
                                                    activations[layer_index].begin(),
                                                    activations[layer_index].end());
        }
    }

    std::vector<double> batch_layer_means;
    batch_layer_means.reserve(hidden_layers);
    for (const auto& layer_vals : layer_summaries) {
        double mean = 0.0;
        for (double value : layer_vals) {
            mean += value;
        }
        batch_layer_means.push_back(layer_vals.empty() ? 0.0 : mean / static_cast<double>(layer_vals.size()));
    }

    size_t tp = 0, tn = 0, fp = 0, fn = 0;
    for (size_t i = 0; i < probabilities.size(); ++i) {
        const bool predicted = probabilities[i] >= 0.5;
        const bool target = labels[i] == 1;
        if (predicted && target) ++tp;
        if (!predicted && !target) ++tn;
        if (predicted && !target) ++fp;
        if (!predicted && target) ++fn;
    }
    const double batch_accuracy = static_cast<double>(tp + tn) / static_cast<double>(probabilities.size());
    const double batch_precision = (tp + fp == 0) ? 0.0 : static_cast<double>(tp) / static_cast<double>(tp + fp);
    const double batch_recall = (tp + fn == 0) ? 0.0 : static_cast<double>(tp) / static_cast<double>(tp + fn);
    const double batch_auc = compute_auc(probabilities, labels);
    const double batch_loss = std::accumulate(sample_losses.begin(), sample_losses.end(), 0.0) / static_cast<double>(sample_losses.size());

    std::cout << "\n";
    std::cout << "==============================================================\n";
    std::cout << "                 BATCH ANALYSIS REPORT                       \n";
    std::cout << "==============================================================\n";
    std::vector<std::string> activation_names;
    for (const auto& activation : nn.get_activation_sequence()) {
        activation_names.push_back(activation_name(activation));
    }
    std::cout << "Activation functions per layer: [";
    for (size_t i = 0; i < activation_names.size(); ++i) {
        if (i > 0) std::cout << ", ";
        std::cout << activation_names[i];
    }
    std::cout << "]\n";
    std::cout << "Epoch " << epoch << " | Batch " << batch_index << " | Samples " << batch.size()
              << " | Loss " << std::fixed << std::setprecision(6) << batch_loss
              << " | Accuracy " << std::fixed << std::setprecision(4) << batch_accuracy * 100.0 << "%"
              << " | AUC " << std::fixed << std::setprecision(4) << batch_auc << "\n";
    std::cout << "--------------------------------------------------------------\n";

    std::cout << "Input batch snapshot (first 5 rows):\n";
    for (size_t i = 0; i < std::min<size_t>(batch.size(), 5); ++i) {
        const auto activations = nn.forward(batch[i].features);
        std::cout << "  Row " << i << " -> input=" << format_vector_preview(batch[i].features, 8)
                  << " | target=" << batch[i].target << " | final_output=" << std::fixed << std::setprecision(4) << activations.back()[0]
                  << " | prob=" << std::fixed << std::setprecision(4) << probabilities[i]
                  << " | loss=" << std::fixed << std::setprecision(4) << sample_losses[i] << "\n";

        for (size_t layer_index = 1; layer_index < activations.size(); ++layer_index) {
            std::cout << "    Layer " << layer_index << " output=" << format_vector_preview(activations[layer_index], 8) << "\n";
        }
    }

    std::cout << "Hidden layer output summary:\n";
    for (size_t layer_index = 0; layer_index < layer_summaries.size(); ++layer_index) {
        std::vector<double> layer_values = layer_summaries[layer_index];
        std::vector<double> mean_values;
        mean_values.reserve(batch.size());
        for (size_t row = 0; row < batch.size(); ++row) {
            const size_t offset = row * (layer_values.size() / batch.size());
            std::vector<double> row_values(layer_values.begin() + static_cast<std::ptrdiff_t>(offset),
                                          layer_values.begin() + static_cast<std::ptrdiff_t>(offset + (layer_values.size() / batch.size())));
            double row_mean = 0.0;
            for (double value : row_values) {
                row_mean += value;
            }
            mean_values.push_back(row_mean / static_cast<double>(row_values.size()));
        }
        std::cout << "  Layer " << (layer_index + 1) << " mean activation = " << format_vector_preview(mean_values, 5)
                  << " | batch avg = " << std::fixed << std::setprecision(4) << batch_layer_means[layer_index] << "\n";
    }

    std::vector<int> predicted_labels;
    predicted_labels.reserve(probabilities.size());
    for (double probability : probabilities) {
        predicted_labels.push_back(probability >= 0.5 ? 1 : 0);
    }

    std::cout << "Final batch output probabilities:\n";
    std::cout << "  " << format_vector_preview(probabilities, 12) << "\n";
    std::cout << "  Predicted labels: " << format_vector_preview_int(predicted_labels, 12) << "\n";

    std::cout << "Loss graph (per-sample, relative scale):\n";
    double max_sample_loss = *std::max_element(sample_losses.begin(), sample_losses.end());
    max_sample_loss = std::max(max_sample_loss, 1e-6);
    for (size_t i = 0; i < sample_losses.size(); ++i) {
        std::cout << "  [" << std::setw(2) << i << "] " << ascii_bar(sample_losses[i], max_sample_loss, 20)
                  << " loss=" << std::fixed << std::setprecision(4) << sample_losses[i] << "\n";
    }

    std::cout << "Batch metrics:\n";
    std::cout << "  Precision = " << std::fixed << std::setprecision(4) << batch_precision << " | Recall = " << batch_recall
              << " | Accuracy = " << batch_accuracy << " | AUC = " << batch_auc << "\n";
    print_confusion_matrix(tp, tn, fp, fn);
    std::cout << "--------------------------------------------------------------\n";
}

// -----------------------------------------------------------------------------
// main
//
// This is the entry point for the whole project. The program:
// 1. loads configuration from config.json or CLI arguments
// 2. prepares the dataset using the schema-driven pipeline
// 3. builds the neural network topology
// 4. trains it for the requested number of epochs
// 5. evaluates on validation or test data
// 6. exports the trained model and prediction output
// -----------------------------------------------------------------------------
int main(int argc, char* argv[]) {
    std::cout << "==================================================" << std::endl;
    std::cout << "      Generic Neural Network Trainer / Evaluator    " << std::endl;
    std::cout << "==================================================" << std::endl << std::endl;
    std::cout << "Per-batch diagnostics: ON" << std::endl;

    try {
        TrainingConfig config;

        std::string config_path = "config/config.json";
        if (!std::filesystem::exists(config_path) && std::filesystem::exists("config.json")) {
            config_path = "config.json";
        }

        if (std::filesystem::exists(config_path)) {
            apply_json_config(config_path, config);
        }

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help") {
                std::cout << "Usage: neural_net.exe [--config path]" << std::endl;
                std::cout << "All runtime parameters are stored in the JSON config file." << std::endl;
                return 0;
            }
            if (arg == "--config" && i + 1 < argc) {
                config_path = argv[++i];
                apply_json_config(config_path, config);
            } else if (!arg.empty() && arg[0] == '-') {
                throw std::runtime_error("Unsupported CLI argument: " + arg + ". All parameters must be set in the JSON config file.");
            }
        }

        if (config.schema.empty()) {
            config.schema = data_prep::get_default_example_schema();
        }
        if (!config.target_column.empty()) {
            config.schema.target_column = config.target_column;
        }
        if (config.train_csv.empty()) {
            config.train_csv = resolve_dataset_file(config.data_dir, config.dataset_name, "ir_train.csv");
        }
        if (config.test_csv.empty()) {
            config.test_csv = resolve_dataset_file(config.data_dir, config.dataset_name, "ir_test.csv");
        }

        if (config.mode != "trainval" && config.mode != "test" && config.mode != "predict") {
            throw std::runtime_error("Unsupported mode '" + config.mode + "'. Allowed: trainval, test, predict.");
        }
        if (config.train_csv.empty()) {
            throw std::runtime_error("No train CSV configured. Check config.json or pass --train.");
        }
        if (config.mode != "predict" && config.test_csv.empty()) {
            throw std::runtime_error("No test CSV configured. Check config.json or pass --test.");
        }

        validate_required_path(config.train_csv, "Train CSV");
        if (config.mode != "predict") {
            validate_required_path(config.test_csv, "Test CSV");
        }
        validate_positive_int("epochs", config.epochs, 1);
        validate_positive_int("batch_size", config.batch_size, 1);
        validate_positive_int("hidden_width", config.hidden_width, 1);
        validate_positive_int("hidden_layers", config.hidden_layers, 1);
        validate_learning_rate(config.learning_rate);
        validate_positive_size("max_samples", config.max_samples, 1);

        data_prep::FeatureSettings settings;
        if (!config.excluded_group.empty()) {
            if (config.excluded_group == "time") {
                settings.exclude = {
                    "month_sin", "month_cos",
                    "day_of_week_sin", "day_of_week_cos",
                    "departure_hour_sin", "departure_hour_cos"
                };
            } else if (config.excluded_group == "operational") {
                settings.exclude = {
                    "is_weekend", "is_night_departure", "is_peak_hour", "is_festival_season",
                    "track_doubled", "is_hdn_route", "is_electrified", "is_circular_route",
                    "is_monsoon_season", "is_fog_risk", "has_lhb_coaches", "is_rake_shared",
                    "is_overloaded", "late_incoming_rake", "is_special_train"
                };
            } else if (config.excluded_group == "numeric") {
                settings.exclude = {
                    "distance_km", "num_scheduled_stops", "scheduled_travel_hours",
                    "psr_count", "fog_risk_score", "zone_fog_index",
                    "zone_congestion_index", "season_severity_score", "loco_age_years",
                    "coach_age_years", "maintenance_score", "seat_utilisation_pct",
                    "route_historical_ontime_pct"
                };
            }
        }

        if (config.hidden_layers < 1) {
            throw std::invalid_argument("hidden_layers must be >= 1");
        }
        config.activation_functions = normalize_activation_sequence(config.hidden_layers, config.activation_functions);
        if (config.batch_size < 1) {
            throw std::invalid_argument("batch_size must be >= 1");
        }
        if (config.learning_rate <= 0.0 || config.learning_rate > 1.0) {
            throw std::invalid_argument("learning rate must be in (0, 1].");
        }

        if (config.mode == "test" || config.mode == "predict") {
            auto train_prepared = data_prep::prepare_data(config.train_csv, config.schema, config.max_samples, 1337, settings, true, true);
            auto test_prepared = data_prep::prepare_data(config.test_csv, config.schema, config.max_samples, 1337, settings, false, false);

            if (train_prepared.feature_names.size() != test_prepared.feature_names.size()) {
                throw std::runtime_error("Train and test features do not match. Use the same feature pipeline on both files.");
            }

            std::vector<int> topology;
            topology.push_back(static_cast<int>(train_prepared.feature_names.size()));
            for (int i = 0; i < config.hidden_layers; ++i) {
                topology.push_back(config.hidden_width);
            }
            topology.push_back(1);

            NeuralNetwork nn(topology, convert_to_activation_types(config.activation_functions));
            const auto& train_samples = train_prepared.samples;
            const auto& test_samples = test_prepared.samples;
            const size_t validation_start = train_prepared.validation_start;

            std::cout << "Mode: " << config.mode << std::endl;
            std::cout << "Run folder: " << std::filesystem::path(config.report_output).parent_path().string() << std::endl;
            std::cout << "Train data: " << config.train_csv << std::endl;
            std::cout << "Test data:  " << config.test_csv << std::endl;
            std::cout << "Train rows: " << train_samples.size() << " (" << validation_start
                      << " train, " << train_samples.size() - validation_start
                      << " validation)" << std::endl;
            std::cout << "Test rows: " << test_samples.size() << std::endl;
            std::cout << "Features after encoding: " << train_prepared.feature_names.size()
                      << " | Target: is_delayed | Epochs: " << config.epochs
                      << " | Batch size: " << config.batch_size
                      << " | Learning rate: " << config.learning_rate
                      << " | Hidden layers: " << config.hidden_layers
                      << " | Hidden width: " << config.hidden_width
                      << " | Activations: [";
            for (size_t i = 0; i < config.activation_functions.size(); ++i) {
                if (i > 0) std::cout << ", ";
                std::cout << config.activation_functions[i];
            }
            std::cout << "]" << std::endl << std::endl;

            std::vector<std::string> batch_summary_lines;
            std::vector<std::string> batch_detail_sections;

            for (int epoch = 1; epoch <= config.epochs; ++epoch) {
                double total_loss = 0.0;
                size_t processed_rows = 0;

                for (size_t batch_start = 0; batch_start < validation_start; batch_start += static_cast<size_t>(config.batch_size)) {
                    const size_t batch_end = std::min(validation_start, batch_start + static_cast<size_t>(config.batch_size));
                    double batch_loss = 0.0;
                    std::vector<data_prep::Sample> batch_samples;
                    for (size_t row = batch_start; row < batch_end; ++row) {
                        batch_samples.push_back(train_samples[row]);
                        batch_loss += nn.train_sample(
                            train_samples[row].features, {train_samples[row].target}, config.learning_rate);
                        ++processed_rows;
                    }

                    if (config.debug_batches) {
                        print_batch_analysis(nn, batch_samples, epoch, batch_start / static_cast<size_t>(config.batch_size), true);
                        const std::string batch_md = build_batch_markdown_section(nn, batch_samples, epoch, batch_start / static_cast<size_t>(config.batch_size));
                        if (!batch_md.empty()) {
                            batch_detail_sections.push_back(batch_md);
                        }
                    }

                    if (!batch_samples.empty()) {
                        const double batch_accuracy = compute_accuracy_for_batch(nn, batch_samples);
                        const double batch_auc = compute_auc_for_batch(nn, batch_samples);
                        std::ostringstream summary;
                        summary << "Epoch " << epoch << " | Batch " << (batch_start / static_cast<size_t>(config.batch_size))
                                << " | Loss " << std::fixed << std::setprecision(6) << (batch_loss / static_cast<double>(batch_samples.size()))
                                << " | Acc " << std::fixed << std::setprecision(4) << batch_accuracy
                                << " | AUC " << std::fixed << std::setprecision(4) << batch_auc;
                        batch_summary_lines.push_back(summary.str());
                    }

                    if (processed_rows > 0) {
                        total_loss += batch_loss;
                    }
                }

                total_loss /= static_cast<double>(processed_rows == 0 ? 1 : processed_rows);

                if (epoch == 1 || epoch % 5 == 0 || epoch == config.epochs) {
                    std::cout << "Epoch " << std::setw(3) << epoch
                              << " | Batch size: " << config.batch_size
                              << " | Loss: " << std::fixed << std::setprecision(6)
                              << total_loss << std::endl;
                }
            }

            if (config.mode == "predict") {
                std::ofstream out(config.prediction_output);
                if (!out) {
                    throw std::runtime_error("Could not open prediction output file: " + config.prediction_output);
                }

                out << "row_index,probability,predicted_is_delayed\n";

                std::cout << std::endl << "Predictions for unlabeled test CSV:" << std::endl;
                std::cout << "Output CSV: " << config.prediction_output << std::endl;
                for (size_t row = 0; row < test_samples.size(); ++row) {
                    const double prob = nn.predict(test_samples[row].features)[0];
                    const int predicted = prob >= 0.5 ? 1 : 0;
                    out << row << "," << std::fixed << std::setprecision(6) << prob << "," << predicted << "\n";
                    std::cout << "Row " << row << ": probability=" << std::fixed << std::setprecision(6)
                              << prob << ", predicted_is_delayed=" << predicted << std::endl;
                }
                out.close();
                return 0;
            }

            size_t correct = 0;
            size_t true_positive = 0;
            size_t false_positive = 0;
            size_t false_negative = 0;
            for (size_t row = 0; row < test_samples.size(); ++row) {
                const bool prediction = nn.predict(test_samples[row].features)[0] >= 0.5;
                const bool target = test_samples[row].target >= 0.5;
                correct += prediction == target;
                true_positive += prediction && target;
                false_positive += prediction && !target;
                false_negative += !prediction && target;
            }

            const double test_size = static_cast<double>(test_samples.size());
            const double precision = true_positive + false_positive == 0
                ? 0.0
                : static_cast<double>(true_positive) / (true_positive + false_positive);
            const double recall = true_positive + false_negative == 0
                ? 0.0
                : static_cast<double>(true_positive) / (true_positive + false_negative);

            std::cout << std::endl << "Test accuracy: " << std::setprecision(2)
                      << 100.0 * correct / test_size << "%" << std::endl;
            std::cout << "Delayed precision: " << 100.0 * precision << "%" << std::endl;
            std::cout << "Delayed recall: " << 100.0 * recall << "%" << std::endl;

            const double final_accuracy = 100.0 * correct / test_size;
            const double final_precision = precision;
            const double final_recall = recall;
            const double final_auc = compute_auc_for_dataset(nn, test_samples);
            write_run_report(config,
                             std::filesystem::path(config.report_output).parent_path().string(),
                             batch_summary_lines,
                             batch_detail_sections,
                             train_samples.size(),
                             test_samples.size(),
                             train_prepared.feature_names.size(),
                             final_accuracy / 100.0,
                             final_precision,
                             final_recall,
                             final_auc,
                             "This run produced predictions in the timestamped run folder, and no model_export artifact was created.");
            std::cout << "Report: " << config.report_output << std::endl;
            return 0;
        }

        auto prepared = data_prep::prepare_data(config.train_csv, config.schema, config.max_samples, 1337, settings, true, true);
        const auto& samples = prepared.samples;
        const size_t validation_start = prepared.validation_start;

        std::vector<int> topology;
        topology.push_back(static_cast<int>(prepared.feature_names.size()));
        for (int i = 0; i < config.hidden_layers; ++i) {
            topology.push_back(config.hidden_width);
        }
        topology.push_back(1);

        std::vector<std::string> batch_summary_lines;
        std::vector<std::string> batch_detail_sections;
        NeuralNetwork nn(topology, convert_to_activation_types(config.activation_functions));

        std::cout << "Mode: TRAIN/VALIDATION" << std::endl;
        std::cout << "Run folder: " << std::filesystem::path(config.report_output).parent_path().string() << std::endl;
        std::cout << "Data: " << config.train_csv << std::endl;
        std::cout << "Rows: " << samples.size() << " (" << validation_start
              << " train, " << samples.size() - validation_start
              << " validation)" << std::endl;
        std::cout << "Features after encoding: " << prepared.feature_names.size()
                  << " | Target: is_delayed | Epochs: " << config.epochs
                  << " | Batch size: " << config.batch_size
                  << " | Learning rate: " << config.learning_rate
                  << " | Hidden layers: " << config.hidden_layers
                  << " | Hidden width: " << config.hidden_width
                  << " | Activations: [";
        for (size_t i = 0; i < config.activation_functions.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << config.activation_functions[i];
        }
        std::cout << "]" << std::endl << std::endl;

        for (int epoch = 1; epoch <= config.epochs; ++epoch) {
            double total_loss = 0.0;
            size_t processed_rows = 0;

            for (size_t batch_start = 0; batch_start < validation_start; batch_start += static_cast<size_t>(config.batch_size)) {
                const size_t batch_end = std::min(validation_start, batch_start + static_cast<size_t>(config.batch_size));
                double batch_loss = 0.0;
                std::vector<data_prep::Sample> batch_samples;

                for (size_t row = batch_start; row < batch_end; ++row) {
                    batch_samples.push_back(samples[row]);
                    batch_loss += nn.train_sample(
                        samples[row].features, {samples[row].target}, config.learning_rate);
                    ++processed_rows;
                }

                if (config.debug_batches) {
                    print_batch_analysis(nn, batch_samples, epoch, batch_start / static_cast<size_t>(config.batch_size), true);
                    const std::string batch_md = build_batch_markdown_section(nn, batch_samples, epoch, batch_start / static_cast<size_t>(config.batch_size));
                    if (!batch_md.empty()) {
                        batch_detail_sections.push_back(batch_md);
                    }
                }

                if (!batch_samples.empty()) {
                    const double batch_accuracy = compute_accuracy_for_batch(nn, batch_samples);
                    const double batch_auc = compute_auc_for_batch(nn, batch_samples);
                    std::ostringstream summary;
                    summary << "Epoch " << epoch << " | Batch " << (batch_start / static_cast<size_t>(config.batch_size))
                            << " | Loss " << std::fixed << std::setprecision(6) << (batch_loss / static_cast<double>(batch_samples.size()))
                            << " | Acc " << std::fixed << std::setprecision(4) << batch_accuracy
                            << " | AUC " << std::fixed << std::setprecision(4) << batch_auc;
                    batch_summary_lines.push_back(summary.str());
                }

                if (processed_rows > 0) {
                    total_loss += batch_loss;
                }
            }

            total_loss /= static_cast<double>(processed_rows == 0 ? 1 : processed_rows);

            if (epoch == 1 || epoch % 5 == 0 || epoch == config.epochs) {
                std::cout << "Epoch " << std::setw(3) << epoch
                          << " | Batch size: " << config.batch_size
                          << " | Loss: " << std::fixed << std::setprecision(6)
                          << total_loss << std::endl;
            }
        }

        size_t correct = 0;
        size_t true_positive = 0;
        size_t false_positive = 0;
        size_t false_negative = 0;
        for (size_t row = validation_start; row < samples.size(); ++row) {
            const bool prediction = nn.predict(samples[row].features)[0] >= 0.5;
            const bool target = samples[row].target >= 0.5;
            correct += prediction == target;
            true_positive += prediction && target;
            false_positive += prediction && !target;
            false_negative += !prediction && target;
        }

        const double validation_size = static_cast<double>(
            samples.size() - validation_start);
        const double precision = true_positive + false_positive == 0
            ? 0.0
            : static_cast<double>(true_positive) / (true_positive + false_positive);
        const double recall = true_positive + false_negative == 0
            ? 0.0
            : static_cast<double>(true_positive) / (true_positive + false_negative);

        std::cout << std::endl << "Validation accuracy: " << std::setprecision(2)
              << 100.0 * correct / validation_size << "%" << std::endl;
        std::cout << "Delayed precision: " << 100.0 * precision << "%" << std::endl;
        std::cout << "Delayed recall: " << 100.0 * recall << "%" << std::endl;

        write_run_report(config,
                         std::filesystem::path(config.report_output).parent_path().string(),
                         batch_summary_lines,
                         batch_detail_sections,
                         validation_start,
                         samples.size() - validation_start,
                         prepared.feature_names.size(),
                         100.0 * correct / validation_size,
                         precision,
                         recall,
                         compute_auc_for_dataset(nn, samples, validation_start),
                         "This run used a validation split and generated a markdown summary in the timestamped run folder. No model_export artifact was created.");
        std::cout << "Report: " << config.report_output << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        std::cerr << "Check your config, file paths, and hyperparameters." << std::endl;
        return 1;
    }
}

