#include "data_prep.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct GroupSpec {
    std::string name;
    std::vector<std::string> prefixes;
};

struct Matrix {
    std::vector<std::vector<double>> data;
};

struct LogisticFit {
    std::vector<double> beta;
    double log_likelihood = 0.0;
    double intercept = 0.0;
};

const std::vector<std::string> all_binary = {
    "is_weekend", "is_night_departure", "is_peak_hour", "is_festival_season",
    "track_doubled", "is_hdn_route", "is_electrified", "is_circular_route",
    "is_monsoon_season", "is_fog_risk", "has_lhb_coaches", "is_rake_shared",
    "is_overloaded", "late_incoming_rake", "is_special_train"
};

const std::vector<std::string> all_time = {
    "month_sin", "month_cos", "day_of_week_sin", "day_of_week_cos",
    "departure_hour_sin", "departure_hour_cos"
};

const std::vector<std::string> all_numeric = {
    "distance_km", "num_scheduled_stops", "scheduled_travel_hours",
    "psr_count", "fog_risk_score", "zone_fog_index", "zone_congestion_index",
    "season_severity_score", "loco_age_years", "coach_age_years",
    "maintenance_score", "seat_utilisation_pct", "route_historical_ontime_pct"
};

const std::vector<std::string> all_categories = {
    "train_type", "season", "zone_abbr", "source_station_category",
    "destination_station_category", "traction_type"
};

const std::vector<std::string> category_prefixes = {
    "train_type=", "season=", "zone_abbr=", "source_station_category=",
    "destination_station_category=", "traction_type="
};

std::vector<GroupSpec> build_groups() {
    return {
        {"operational", {"is_weekend", "is_night_departure", "is_peak_hour", "is_festival_season",
                         "track_doubled", "is_hdn_route", "is_electrified", "is_circular_route",
                         "is_monsoon_season", "is_fog_risk", "has_lhb_coaches", "is_rake_shared",
                         "is_overloaded", "late_incoming_rake", "is_special_train"}},
        {"time", {"month_sin", "month_cos", "day_of_week_sin", "day_of_week_cos",
                  "departure_hour_sin", "departure_hour_cos"}},
        {"numeric", {"distance_km", "num_scheduled_stops", "scheduled_travel_hours",
                     "psr_count", "fog_risk_score", "zone_fog_index",
                     "zone_congestion_index", "season_severity_score",
                     "loco_age_years", "coach_age_years", "maintenance_score",
                     "seat_utilisation_pct", "route_historical_ontime_pct"}},
        {"train_type", {"train_type="}},
        {"season", {"season="}},
        {"zone_abbr", {"zone_abbr="}},
        {"source_station_category", {"source_station_category="}},
        {"destination_station_category", {"destination_station_category="}},
        {"traction_type", {"traction_type="}}
    };
}

std::vector<int> indices_for_group(const std::vector<std::string>& names, const GroupSpec& group) {
    std::vector<int> result;
    for (size_t i = 0; i < names.size(); ++i) {
        const auto& name = names[i];
        bool match = false;
        for (const auto& prefix : group.prefixes) {
            if (name == prefix || name.rfind(prefix, 0) == 0) {
                match = true;
                break;
            }
        }
        if (match) {
            result.push_back(static_cast<int>(i));
        }
    }
    return result;
}

std::vector<std::vector<double>> build_design_matrix(const std::vector<data_prep::Sample>& samples,
                                                    const std::vector<int>& included_feature_indices) {
    std::vector<std::vector<double>> X;
    X.reserve(samples.size());
    for (const auto& sample : samples) {
        std::vector<double> row(1 + included_feature_indices.size(), 1.0);
        for (size_t j = 0; j < included_feature_indices.size(); ++j) {
            row[j + 1] = sample.features[static_cast<size_t>(included_feature_indices[j])];
        }
        X.push_back(row);
    }
    return X;
}

double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

std::vector<double> mat_vec_mul(const std::vector<std::vector<double>>& matrix,
                               const std::vector<double>& vector) {
    std::vector<double> result(matrix.size(), 0.0);
    for (size_t i = 0; i < matrix.size(); ++i) {
        double total = 0.0;
        for (size_t j = 0; j < vector.size(); ++j) {
            total += matrix[i][j] * vector[j];
        }
        result[i] = total;
    }
    return result;
}

std::vector<double> solve_linear_system(std::vector<std::vector<double>> A,
                                       std::vector<double> b) {
    const size_t n = A.size();
    for (size_t i = 0; i < n; ++i) {
        A[i].push_back(b[i]);
    }

    for (size_t i = 0; i < n; ++i) {
        size_t pivot = i;
        double pivot_value = std::fabs(A[i][i]);
        for (size_t k = i + 1; k < n; ++k) {
            if (std::fabs(A[k][i]) > pivot_value) {
                pivot = k;
                pivot_value = std::fabs(A[k][i]);
            }
        }
        if (pivot_value < 1e-12) {
            for (size_t j = 0; j < n + 1; ++j) {
                A[i][j] += 1e-8;
            }
        }
        if (pivot != i) {
            std::swap(A[i], A[pivot]);
        }

        const double diag = A[i][i];
        for (size_t j = i; j < n + 1; ++j) {
            A[i][j] /= diag;
        }

        for (size_t row = 0; row < n; ++row) {
            if (row == i) {
                continue;
            }
            const double factor = A[row][i];
            if (factor == 0.0) {
                continue;
            }
            for (size_t j = i; j < n + 1; ++j) {
                A[row][j] -= factor * A[i][j];
            }
        }
    }

    std::vector<double> x(n, 0.0);
    for (size_t i = 0; i < n; ++i) {
        x[i] = A[i][n];
    }
    return x;
}

std::vector<double> build_scores(const std::vector<std::vector<double>>& X,
                                const std::vector<double>& beta) {
    std::vector<double> scores(X.size(), 0.0);
    for (size_t row = 0; row < X.size(); ++row) {
        double eta = 0.0;
        for (size_t col = 0; col < X[row].size(); ++col) {
            eta += X[row][col] * beta[col];
        }
        scores[row] = sigmoid(eta);
    }
    return scores;
}

LogisticFit fit_logistic_regression(const std::vector<data_prep::Sample>& samples,
                                   const std::vector<int>& included_feature_indices) {
    const std::vector<std::vector<double>> X = build_design_matrix(samples, included_feature_indices);
    const size_t p = X[0].size();
    std::vector<double> beta(p, 0.0);

    auto compute_log_likelihood = [&](const std::vector<double>& coefficients) {
        double ll = 0.0;
        for (size_t row = 0; row < X.size(); ++row) {
            double eta = 0.0;
            for (size_t col = 0; col < X[row].size(); ++col) {
                eta += X[row][col] * coefficients[col];
            }
            const double prob = std::max(1e-12, std::min(1.0 - 1e-12, sigmoid(eta)));
            const double target = samples[row].target;
            ll += target * std::log(prob) + (1.0 - target) * std::log(1.0 - prob);
        }
        return ll;
    };

    double current_ll = compute_log_likelihood(beta);
    double learning_rate = 0.05;

    for (int iter = 0; iter < 500; ++iter) {
        std::vector<double> gradient(p, 0.0);
        for (size_t row = 0; row < X.size(); ++row) {
            double eta = 0.0;
            for (size_t col = 0; col < X[row].size(); ++col) {
                eta += X[row][col] * beta[col];
            }
            const double prob = sigmoid(eta);
            const double residual = samples[row].target - prob;
            for (size_t col = 0; col < p; ++col) {
                gradient[col] += X[row][col] * residual;
            }
        }

        const double scale = static_cast<double>(X.size());
        for (size_t col = 0; col < p; ++col) {
            gradient[col] /= scale;
        }

        bool accepted = false;
        std::vector<double> candidate = beta;
        for (int inner = 0; inner < 30; ++inner) {
            for (size_t col = 0; col < p; ++col) {
                candidate[col] = beta[col] + learning_rate * gradient[col];
            }
            const double candidate_ll = compute_log_likelihood(candidate);
            if (candidate_ll >= current_ll) {
                beta = candidate;
                current_ll = candidate_ll;
                accepted = true;
                break;
            }
            learning_rate *= 0.5;
            if (learning_rate < 1e-8) {
                break;
            }
        }

        if (!accepted) {
            break;
        }

        if (std::fabs(learning_rate) < 1e-8) {
            break;
        }

        if (learning_rate > 0.5) {
            learning_rate = 0.1;
        }

        double grad_norm = 0.0;
        for (double value : gradient) {
            grad_norm += value * value;
        }
        if (std::sqrt(grad_norm) < 1e-6) {
            break;
        }
    }

    LogisticFit fit;
    fit.beta = beta;
    fit.log_likelihood = current_ll;
    fit.intercept = beta[0];
    return fit;
}

double log_gamma(double x) {
    static const double coeffs[14] = {
        0.9999999999999971, 57.15623566586292, -59.59796035547549, 14.13609797474175,
        -0.4919138160976202, 0.3399464998481189e-3, 0.4652362892704851e-4,
        -0.9837447530487956e-4, 0.1580887032249125e-3, -0.2102644417241049e-3,
        0.2174396181152126e-3, -0.1643181065367639e-3, 0.8441822398385274e-4,
        -0.2619083840158142e-4
    };
    if (x < 0.5) {
        return log_gamma(1.0 - x) + std::log(std::sin(3.14159265358979323846 * x));
    }
    x -= 1.0;
    double y = coeffs[0];
    for (int i = 1; i < 14; ++i) {
        y += coeffs[i] / (x + static_cast<double>(i));
    }
    const double t = x + 7.5;
    return 0.5 * std::log(2.0 * 3.14159265358979323846) + (x + 0.5) * std::log(t) - t + std::log(y);
}

double regularized_gamma_q(double a, double x) {
    const double EPS = 1e-14;
    const int MAXIT = 1000;
    const double FPMIN = 1e-300;

    if (x < 0.0 || a <= 0.0) {
        return 0.0;
    }
    if (x < a + 1.0) {
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= MAXIT; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::fabs(del) < std::fabs(sum) * EPS) {
                break;
            }
        }
        return 1.0 - sum * std::exp(-x + a * std::log(x) - log_gamma(a));
    }

    double b = x + 1.0 - a;
    double c = 1.0 / FPMIN;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= MAXIT; ++i) {
        const double an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < FPMIN) {
            d = FPMIN;
        }
        c = b + an / c;
        if (std::fabs(c) < FPMIN) {
            c = FPMIN;
        }
        d = 1.0 / d;
        const double delta = d * c;
        h *= delta;
        if (std::fabs(delta - 1.0) < EPS) {
            break;
        }
    }
    return std::exp(-x + a * std::log(x) - log_gamma(a)) * h;
}

double chi_square_p_value(double g_squared, int degrees_of_freedom) {
    if (degrees_of_freedom <= 0) {
        return 1.0;
    }
    return regularized_gamma_q(0.5 * degrees_of_freedom, 0.5 * g_squared);
}

std::vector<int> full_feature_indices(size_t count) {
    std::vector<int> result;
    result.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        result.push_back(static_cast<int>(i));
    }
    return result;
}

std::vector<int> reduced_feature_indices(const std::vector<int>& full_indices,
                                        const std::vector<int>& removed_indices) {
    std::vector<int> sorted_removed = removed_indices;
    std::sort(sorted_removed.begin(), sorted_removed.end());

    std::vector<int> reduced;
    reduced.reserve(full_indices.size());
    for (int index : full_indices) {
        if (!std::binary_search(sorted_removed.begin(), sorted_removed.end(), index)) {
            reduced.push_back(index);
        }
    }
    return reduced;
}

bool is_strict_subset(const std::vector<int>& reduced_indices,
                      const std::vector<int>& full_indices) {
    if (reduced_indices.size() >= full_indices.size()) {
        return false;
    }

    std::vector<int> sorted_full = full_indices;
    std::sort(sorted_full.begin(), sorted_full.end());
    for (int index : reduced_indices) {
        if (!std::binary_search(sorted_full.begin(), sorted_full.end(), index)) {
            return false;
        }
    }
    return true;
}

void print_group_result(const std::string& group_name,
                       const std::vector<int>& group_indices,
                       const std::vector<std::string>& feature_names,
                       const std::vector<data_prep::Sample>& training_samples) {
    const std::vector<int> full_indices = full_feature_indices(feature_names.size());
    const std::vector<int> reduced_indices = reduced_feature_indices(full_indices, group_indices);

    if (!is_strict_subset(reduced_indices, full_indices)) {
        std::cout << "--------------------------------------------------" << std::endl;
        std::cout << "Group: " << group_name << std::endl;
        std::cout << "Status: skipped (reduced model is not a strict subset of the full model)" << std::endl;
        std::cout << "--------------------------------------------------" << std::endl;
        return;
    }

    const LogisticFit reduced_fit = fit_logistic_regression(training_samples, reduced_indices);
    const LogisticFit full_fit = fit_logistic_regression(training_samples, full_indices);
    const int df = static_cast<int>(full_indices.size() - reduced_indices.size());

    if (df <= 0 || full_fit.log_likelihood < reduced_fit.log_likelihood - 1e-8) {
        std::cout << "--------------------------------------------------" << std::endl;
        std::cout << "Group: " << group_name << std::endl;
        std::cout << "Status: invalid comparison (non-nested or no strict nested gain)" << std::endl;
        std::cout << "Added coefficients: " << df << std::endl;
        std::cout << "Log-likelihood reduced: " << std::setprecision(6) << reduced_fit.log_likelihood << std::endl;
        std::cout << "Log-likelihood full:    " << std::setprecision(6) << full_fit.log_likelihood << std::endl;
        std::cout << "LR statistic:          n/a" << std::endl;
        std::cout << "--------------------------------------------------" << std::endl;
        return;
    }

    const double lr_stat = 2.0 * (full_fit.log_likelihood - reduced_fit.log_likelihood);
    if (lr_stat <= 0.0) {
        std::cout << "--------------------------------------------------" << std::endl;
        std::cout << "Group: " << group_name << std::endl;
        std::cout << "Status: invalid comparison (LR <= 0)" << std::endl;
        std::cout << "Added coefficients: " << df << std::endl;
        std::cout << "Log-likelihood reduced: " << std::setprecision(6) << reduced_fit.log_likelihood << std::endl;
        std::cout << "Log-likelihood full:    " << std::setprecision(6) << full_fit.log_likelihood << std::endl;
        std::cout << "LR statistic:          n/a" << std::endl;
        std::cout << "--------------------------------------------------" << std::endl;
        return;
    }

    const double p_value = chi_square_p_value(lr_stat, df);

    std::cout << "--------------------------------------------------" << std::endl;
    std::cout << "Group: " << group_name << std::endl;
    std::cout << "Added coefficients: " << df << std::endl;
    std::cout << "Log-likelihood reduced: " << std::setprecision(6) << reduced_fit.log_likelihood << std::endl;
    std::cout << "Log-likelihood full:    " << std::setprecision(6) << full_fit.log_likelihood << std::endl;
    std::cout << "LR statistic:          " << std::setprecision(6) << lr_stat << std::endl;
    std::cout << "p-value:               " << std::setprecision(6) << p_value << std::endl;
    std::cout << "Decision: " << (p_value < 0.05 ? "group adds value" : "group does not add value") << std::endl;
    std::cout << "--------------------------------------------------" << std::endl;
}

} // namespace

int main(int argc, char* argv[]) {
    try {
        const std::string csv_path = argc > 1 ? argv[1] : "indian-railways-predict-train-delay/ir_train.csv";
        const size_t max_rows = argc > 2 ? std::stoull(argv[2]) : 10000;

        const auto prepared = data_prep::prepare_railway_data(csv_path, max_rows);
        const std::vector<data_prep::Sample>& training = prepared.samples;
        const size_t training_size = prepared.validation_start;

        std::vector<data_prep::Sample> train_rows;
        train_rows.reserve(training_size);
        for (size_t i = 0; i < training_size; ++i) {
            train_rows.push_back(training[i]);
        }

        const auto feature_names = prepared.feature_names;
        const auto groups = build_groups();

        std::cout << "==================================================" << std::endl;
        std::cout << "    Omnibus Likelihood Ratio Tests by Feature Group   " << std::endl;
        std::cout << "==================================================" << std::endl;
        std::cout << "Rows used: " << train_rows.size() << std::endl;
        std::cout << "Features: " << feature_names.size() << std::endl;
        std::cout << std::endl;

        for (const auto& group : groups) {
            const auto indices = indices_for_group(feature_names, group);
            if (indices.empty()) {
                continue;
            }
            print_group_result(group.name, indices, feature_names, train_rows);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        return 1;
    }
}
