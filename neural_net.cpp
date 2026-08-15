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

/**
 * ============================================================================
 * ACTIVATION FUNCTIONS & DERIVATIVES
 * ============================================================================
 */

/**
 * @brief Sigmoid Activation Function: maps any real value into the range (0, 1).
 * Formula: sigma(x) = 1 / (1 + exp(-x))
 * 
 * @param x Input logit (pre-activation value z)
 * @return double Activated output in range (0, 1)
 */
double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

/**
 * @brief Derivative of the Sigmoid Activation Function.
 * Formula: d/dx sigma(x) = sigma(x) * (1 - sigma(x))
 * 
 * @param x Input value
 * @return double Gradient multiplier for backpropagation
 */
double sigmoid_derivative(double x) {
    double s = sigmoid(x);
    return s * (1.0 - s);
}

/**
 * ============================================================================
 * TYPE ALIASES FOR LINEAR ALGEBRA STRUCTURES
 * ============================================================================
 */
using Matrix = std::vector<std::vector<double>>; // 2D matrix (rows x columns)
using Vector = std::vector<double>;              // 1D feature vector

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
    Layer(int in_dim, int out_dim) : input_dim(in_dim), output_dim(out_dim) {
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

    const std::string root_legacy = "indian-railways-predict-train-delay/" + file_name;
    if (std::filesystem::exists(root_legacy)) {
        return root_legacy;
    }

    return primary;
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
    std::string dataset_name = "railways";
    std::string train_csv = resolve_dataset_file("data", "railways", "ir_train.csv");
    std::string test_csv = resolve_dataset_file("data", "railways", "ir_test.csv");
    std::string target_column = "is_delayed";
    std::string excluded_group = "";
    std::string prediction_output = "predictions.csv";
    std::string model_output = "model_export.json";
    size_t max_samples = 10000;
    int epochs = 30;
    int batch_size = 32;
    double learning_rate = 0.5;
    int hidden_width = 16;
    int hidden_layers = 1;
    data_prep::DatasetSchema schema = data_prep::get_default_railway_schema();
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

    const std::string model_output_value = extract_json_value(json_text, "model_output");
    if (!model_output_value.empty()) {
        config.model_output = model_output_value;
    }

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

    const auto binary_columns = extract_json_string_array(json_text, "binary_columns");
    if (!binary_columns.empty()) {
        config.schema.binary_columns = binary_columns;
    }
    const auto cyclical_columns = extract_json_string_array(json_text, "cyclical_columns");
    if (!cyclical_columns.empty()) {
        config.schema.cyclical_columns = cyclical_columns;
    }
    const auto continuous_columns = extract_json_string_array(json_text, "continuous_columns");
    if (!continuous_columns.empty()) {
        config.schema.continuous_columns = continuous_columns;
    }
    const auto categorical_columns = extract_json_string_array(json_text, "categorical_columns");
    if (!categorical_columns.empty()) {
        config.schema.categorical_columns = categorical_columns;
    }
    const auto ignore_columns = extract_json_string_array(json_text, "ignore_columns");
    if (!ignore_columns.empty()) {
        config.schema.ignore_columns = ignore_columns;
    }
    const auto cyclical_periods = extract_json_double_array(json_text, "cyclical_periods");
    if (!cyclical_periods.empty()) {
        config.schema.cyclical_periods = cyclical_periods;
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

    const std::string excluded_value = extract_json_value(json_text, "excluded_group");
    if (!excluded_value.empty()) {
        config.excluded_group = excluded_value;
    }

    const std::string prediction_output_value = extract_json_value(json_text, "prediction_output");
    if (!prediction_output_value.empty()) {
        config.prediction_output = prediction_output_value;
    }

    if (config.model_output.empty()) {
        config.model_output = "model_export.json";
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
    validate_learning_rate(config.learning_rate);
    validate_positive_size("max_samples", config.max_samples, 1);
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

public:
    /**
     * @brief Constructs a Multi-Layer Perceptron given a network topology.
     * 
     * @param topology Vector defining node counts per layer, e.g., {2, 4, 1}
     *                 means 2 inputs, 1 hidden layer with 4 nodes, 1 output node.
     */
    NeuralNetwork(const std::vector<int>& topology) {
        if (topology.empty()) {
            throw std::invalid_argument("Network topology cannot be empty.");
        }
        for (size_t i = 0; i < topology.size() - 1; ++i) {
            if (topology[i] <= 0 || topology[i + 1] <= 0) {
                throw std::invalid_argument("All topology dimensions must be positive. Received invalid network shape.");
            }
            layers.emplace_back(topology[i], topology[i + 1]);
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
    std::vector<Vector> forward(const Vector& input) const {
        if (layers.empty()) {
            throw std::runtime_error("Cannot forward-propagate: network has no layers.");
        }
        if (static_cast<int>(input.size()) != layers.front().input_dim) {
            throw std::runtime_error("Input dimension mismatch: expected " + std::to_string(layers.front().input_dim) +
                " features, got " + std::to_string(input.size()) + ".");
        }

        std::vector<Vector> activations;
        activations.push_back(input); // Layer 0 activation is the raw input

        Vector current = input;
        for (const auto& layer : layers) {
            if (static_cast<int>(current.size()) != layer.input_dim) {
                throw std::runtime_error("Layer input mismatch: expected " + std::to_string(layer.input_dim) +
                    " values, got " + std::to_string(current.size()) + ".");
            }
            Vector next(layer.output_dim, 0.0);
            for (int i = 0; i < layer.output_dim; ++i) {
                // Compute linear combination z = b_i + sum(W_ij * x_j)
                double z = layer.biases[i];
                for (int j = 0; j < layer.input_dim; ++j) {
                    z += layer.weights[i][j] * current[j];
                }
                // Apply non-linear activation function
                next[i] = sigmoid(z);
            }
            activations.push_back(next);
            current = next; // Feed forward to the next layer
        }

        return activations;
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
                      double learning_rate) const {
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

        // Step 1: Forward pass to get activations at all layers
        auto activations = forward(input);
        int num_layers = layers.size();

        // Vector to store error gradients (deltas) for each layer
        std::vector<Vector> deltas(num_layers);

        // --- BACKPROPAGATION STEP 1: OUTPUT LAYER ERROR ---
        const auto& output = activations.back();
        deltas.back().resize(layers.back().output_dim);
        double sample_loss = 0.0;

        for (int i = 0; i < layers.back().output_dim; ++i) {
            double error = output[i] - target[i];
            sample_loss += 0.5 * error * error; // Accumulate MSE loss
            // delta^L = (a - y) * sigmoid_derivative(z)
            deltas.back()[i] = error * output[i] * (1.0 - output[i]);
        }

        // --- BACKPROPAGATION STEP 2: HIDDEN LAYERS ERROR ---
        // Propagate deltas backward from layer L-1 down to layer 0
        for (int l = num_layers - 2; l >= 0; --l) {
            deltas[l].resize(layers[l].output_dim);
            for (int i = 0; i < layers[l].output_dim; ++i) {
                double error = 0.0;
                // Sum error contributions from all nodes in the next layer (l+1)
                for (int j = 0; j < layers[l + 1].output_dim; ++j) {
                    error += layers[l + 1].weights[j][i] * deltas[l + 1][j];
                }
                double a = activations[l + 1][i]; // Activation of current hidden layer node
                deltas[l][i] = error * a * (1.0 - a);
            }
        }

        // --- BACKPROPAGATION STEP 3: UPDATE WEIGHTS & BIASES ---
        // Apply stochastic gradient descent updates across all parameters
        for (int l = 0; l < num_layers; ++l) {
            for (int i = 0; i < layers[l].output_dim; ++i) {
                for (int j = 0; j < layers[l].input_dim; ++j) {
                    // dLoss/dW_ij = delta_i^l * a_j^(l-1)
                    double grad = deltas[l][i] * activations[l][j];
                    layers[l].weights[i][j] -= learning_rate * grad;
                }
                // dLoss/db_i = delta_i^l
                layers[l].biases[i] -= learning_rate * deltas[l][i];
            }
        }

        return sample_loss;
    }
};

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

    try {
        TrainingConfig config;

        std::string config_path = "config.json";
        if (std::filesystem::exists(config_path)) {
            apply_json_config(config_path, config);
        }

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help") {
                std::cout << "Usage: neural_net.exe [--config path] [--mode trainval|test|predict] [--train path] [--test path] [--epochs N] [--batch-size N] [--lr value] [--hidden-width N] [--hidden-layers N] [--exclude time|operational|numeric] [--output path] [--model-output path]" << std::endl;
                return 0;
            }
            if (arg == "--config" && i + 1 < argc) {
                config_path = argv[++i];
                apply_json_config(config_path, config);
            } else if (arg == "--mode" && i + 1 < argc) {
                config.mode = argv[++i];
            } else if (arg == "--data-dir" && i + 1 < argc) {
                config.data_dir = argv[++i];
            } else if (arg == "--dataset" && i + 1 < argc) {
                config.dataset_name = argv[++i];
            } else if (arg == "--train" && i + 1 < argc) {
                config.train_csv = argv[++i];
            } else if (arg == "--test" && i + 1 < argc) {
                config.test_csv = argv[++i];
            } else if (arg == "--max-samples" && i + 1 < argc) {
                config.max_samples = std::stoull(argv[++i]);
            } else if (arg == "--epochs" && i + 1 < argc) {
                config.epochs = std::stoi(argv[++i]);
            } else if (arg == "--batch-size" && i + 1 < argc) {
                config.batch_size = std::stoi(argv[++i]);
            } else if (arg == "--lr" && i + 1 < argc) {
                config.learning_rate = std::stod(argv[++i]);
            } else if (arg == "--hidden-width" && i + 1 < argc) {
                config.hidden_width = std::stoi(argv[++i]);
            } else if (arg == "--hidden-layers" && i + 1 < argc) {
                config.hidden_layers = std::stoi(argv[++i]);
            } else if (arg == "--exclude" && i + 1 < argc) {
                config.excluded_group = argv[++i];
            } else if (arg == "--output" && i + 1 < argc) {
                config.prediction_output = argv[++i];
            } else if (arg == "--model-output" && i + 1 < argc) {
                config.model_output = argv[++i];
            } else if (!arg.empty() && arg[0] == '-') {
                throw std::runtime_error("Unknown argument: " + arg);
            }
        }

        if (config.schema.empty()) {
            config.schema = data_prep::get_default_railway_schema();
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

            NeuralNetwork nn(topology);
            const auto& train_samples = train_prepared.samples;
            const auto& test_samples = test_prepared.samples;
            const size_t validation_start = train_prepared.validation_start;

            std::cout << "Mode: " << config.mode << std::endl;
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
                      << " | Hidden width: " << config.hidden_width << std::endl << std::endl;

            for (int epoch = 1; epoch <= config.epochs; ++epoch) {
                double total_loss = 0.0;
                size_t processed_rows = 0;

                for (size_t batch_start = 0; batch_start < validation_start; batch_start += static_cast<size_t>(config.batch_size)) {
                    const size_t batch_end = std::min(validation_start, batch_start + static_cast<size_t>(config.batch_size));
                    double batch_loss = 0.0;

                    for (size_t row = batch_start; row < batch_end; ++row) {
                        batch_loss += nn.train_sample(
                            train_samples[row].features, {train_samples[row].target}, config.learning_rate);
                        ++processed_rows;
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

            nn.export_model(config.model_output,
                            train_prepared.feature_names,
                            config.schema.target_column,
                            config.train_csv,
                            config.excluded_group,
                            config.epochs,
                            config.hidden_width,
                            config.hidden_layers,
                            config.learning_rate);
            std::cout << "Model export: " << config.model_output << std::endl;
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

        NeuralNetwork nn(topology);

        std::cout << "Mode: TRAIN/VALIDATION" << std::endl;
        std::cout << "Data: " << config.train_csv << std::endl;
        std::cout << "Rows: " << samples.size() << " (" << validation_start
              << " train, " << samples.size() - validation_start
              << " validation)" << std::endl;
        std::cout << "Features after encoding: " << prepared.feature_names.size()
                  << " | Target: is_delayed | Epochs: " << config.epochs
                  << " | Batch size: " << config.batch_size
                  << " | Learning rate: " << config.learning_rate
                  << " | Hidden layers: " << config.hidden_layers
                  << " | Hidden width: " << config.hidden_width << std::endl << std::endl;

        for (int epoch = 1; epoch <= config.epochs; ++epoch) {
            double total_loss = 0.0;
            size_t processed_rows = 0;

            for (size_t batch_start = 0; batch_start < validation_start; batch_start += static_cast<size_t>(config.batch_size)) {
                const size_t batch_end = std::min(validation_start, batch_start + static_cast<size_t>(config.batch_size));
                double batch_loss = 0.0;

                for (size_t row = batch_start; row < batch_end; ++row) {
                    batch_loss += nn.train_sample(
                        samples[row].features, {samples[row].target}, config.learning_rate);
                    ++processed_rows;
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

        nn.export_model(config.model_output,
                        prepared.feature_names,
                        config.schema.target_column,
                        config.train_csv,
                        config.excluded_group,
                        config.epochs,
                        config.hidden_width,
                        config.hidden_layers,
                        config.learning_rate);
        std::cout << "Model export: " << config.model_output << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        std::cerr << "Check your config, file paths, and hyperparameters." << std::endl;
        return 1;
    }
}

