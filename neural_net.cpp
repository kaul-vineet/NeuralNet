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
struct TrainingConfig {
    std::string mode = "trainval";
    std::string train_csv = "indian-railways-predict-train-delay/ir_train.csv";
    std::string test_csv = "indian-railways-predict-train-delay/ir_test.csv";
    std::string excluded_group = "";
    std::string prediction_output = "predictions.csv";
    size_t max_samples = 10000;
    int epochs = 30;
    int batch_size = 32;
    double learning_rate = 0.5;
    int hidden_width = 16;
    int hidden_layers = 1;
};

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
        for (size_t i = 0; i < topology.size() - 1; ++i) {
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
    std::vector<Vector> forward(const Vector& input) const {
        std::vector<Vector> activations;
        activations.push_back(input); // Layer 0 activation is the raw input

        Vector current = input;
        for (const auto& layer : layers) {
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
    double train_sample(const Vector& input, const Vector& target, double learning_rate) {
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

int main(int argc, char* argv[]) {
    std::cout << "==================================================" << std::endl;
    std::cout << "       Indian Railways Delay Classifier v1.0      " << std::endl;
    std::cout << "==================================================" << std::endl << std::endl;

    TrainingConfig config;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--mode" && i + 1 < argc) {
            config.mode = argv[++i];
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
        } else if (i == 1 && config.mode == "trainval") {
            config.train_csv = arg;
            if (argc > 2) config.max_samples = std::stoull(argv[2]);
            if (argc > 3) config.epochs = std::stoi(argv[3]);
            if (argc > 4) config.learning_rate = std::stod(argv[4]);
            if (argc > 5) config.hidden_width = std::stoi(argv[5]);
            if (argc > 6) config.hidden_layers = std::stoi(argv[6]);
            if (argc > 7) config.excluded_group = argv[7];
            break;
        }
    }

    try {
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

        if (config.mode == "test" || config.mode == "predict") {
            auto train_prepared = data_prep::prepare_railway_data(config.train_csv, config.max_samples, 1337, settings, true, true);
            auto test_prepared = data_prep::prepare_railway_data(config.test_csv, config.max_samples, 1337, settings, false, false);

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
            return 0;
        }

        auto prepared = data_prep::prepare_railway_data(config.train_csv, config.max_samples, 1337, settings, true, true);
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
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        return 1;
    }
}

