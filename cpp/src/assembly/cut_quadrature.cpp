#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "native_fem/python_bindings.hpp"

namespace py = pybind11;

namespace {

using Point = std::array<double, 2>;
using Point3 = std::array<double, 3>;
using ReferenceTetrahedron = std::array<Point3, 4>;

std::pair<std::vector<double>, std::vector<double>> gauss_legendre_unit(
    int count);

Point3 subtract(const Point3& left, const Point3& right) {
    return {left[0] - right[0], left[1] - right[1], left[2] - right[2]};
}

Point3 cross(const Point3& left, const Point3& right) {
    return {
        left[1] * right[2] - left[2] * right[1],
        left[2] * right[0] - left[0] * right[2],
        left[0] * right[1] - left[1] * right[0],
    };
}

double dot(const Point3& left, const Point3& right) {
    return left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
}

double norm(const Point3& value) {
    return std::sqrt(dot(value, value));
}

std::vector<std::pair<std::array<double, 4>, double>> tetrahedron_rule(
    int intorder) {
    using Entry = std::pair<std::array<double, 4>, double>;
    if (intorder == 1) return {Entry{{.25, .25, .25, .25}, 1. / 6.}};
    if (intorder == 2) {
        constexpr double a = .5854101966249685;
        constexpr double b = .1381966011250105;
        return {
            Entry{{a, b, b, b}, 1. / 24.}, Entry{{b, a, b, b}, 1. / 24.},
            Entry{{b, b, a, b}, 1. / 24.}, Entry{{b, b, b, a}, 1. / 24.},
        };
    }
    const int count = std::max(
        2, static_cast<int>(std::ceil((intorder + 3.) / 2.)));
    const auto [points, weights] = gauss_legendre_unit(count);
    std::vector<Entry> result;
    result.reserve(static_cast<std::size_t>(count * count * count));
    for (int first = 0; first < count; ++first) {
        const double u = points[static_cast<std::size_t>(first)];
        for (int second = 0; second < count; ++second) {
            const double v = points[static_cast<std::size_t>(second)];
            for (int third = 0; third < count; ++third) {
                const double w = points[static_cast<std::size_t>(third)];
                const double x = u;
                const double y = (1. - u) * v;
                const double z = (1. - u) * (1. - v) * w;
                result.push_back({
                    {1. - x - y - z, x, y, z},
                    weights[static_cast<std::size_t>(first)] *
                        weights[static_cast<std::size_t>(second)] *
                        weights[static_cast<std::size_t>(third)] *
                        (1. - u) * (1. - u) * (1. - v),
                });
            }
        }
    }
    return result;
}

std::vector<Point3> clipped_tetrahedron(
    const std::array<double, 4>& values, double tolerance) {
    const std::array<Point3, 4> canonical{{
        Point3{0., 0., 0.}, Point3{1., 0., 0.},
        Point3{0., 1., 0.}, Point3{0., 0., 1.},
    }};
    std::vector<Point3> vertices;
    for (int index = 0; index < 4; ++index) {
        if (values[static_cast<std::size_t>(index)] <= tolerance)
            vertices.push_back(canonical[static_cast<std::size_t>(index)]);
    }
    for (int first = 0; first < 4; ++first) {
        for (int second = first + 1; second < 4; ++second) {
            const double left = values[static_cast<std::size_t>(first)];
            const double right = values[static_cast<std::size_t>(second)];
            const bool crosses =
                (left < -tolerance && right > tolerance) ||
                (right < -tolerance && left > tolerance);
            if (!crosses) continue;
            const double fraction = left / (left - right);
            Point3 point{};
            for (int axis = 0; axis < 3; ++axis) {
                point[static_cast<std::size_t>(axis)] =
                    canonical[static_cast<std::size_t>(first)]
                        [static_cast<std::size_t>(axis)] + fraction *
                    (canonical[static_cast<std::size_t>(second)]
                        [static_cast<std::size_t>(axis)] -
                     canonical[static_cast<std::size_t>(first)]
                        [static_cast<std::size_t>(axis)]);
            }
            vertices.push_back(point);
        }
    }
    std::vector<Point3> unique;
    for (const auto& point : vertices) {
        const bool duplicate = std::any_of(
            unique.begin(), unique.end(), [&](const Point3& other) {
                return norm(subtract(point, other)) <= 1.e-13;
            });
        if (!duplicate) unique.push_back(point);
    }
    return unique;
}

std::vector<ReferenceTetrahedron> tetrahedralize_polytope(
    const std::vector<Point3>& vertices) {
    std::vector<ReferenceTetrahedron> result;
    if (vertices.size() < 4) return result;
    Point3 center{};
    for (const auto& point : vertices) {
        for (int axis = 0; axis < 3; ++axis)
            center[static_cast<std::size_t>(axis)] +=
                point[static_cast<std::size_t>(axis)] / vertices.size();
    }
    std::vector<std::vector<std::size_t>> faces;
    constexpr double plane_tolerance = 1.e-12;
    for (std::size_t first = 0; first < vertices.size(); ++first) {
        for (std::size_t second = first + 1; second < vertices.size(); ++second) {
            for (std::size_t third = second + 1; third < vertices.size(); ++third) {
                Point3 normal = cross(
                    subtract(vertices[second], vertices[first]),
                    subtract(vertices[third], vertices[first]));
                const double normal_length = norm(normal);
                if (normal_length <= plane_tolerance) continue;
                for (double& value : normal) value /= normal_length;
                std::vector<double> distances(vertices.size());
                bool positive = false;
                bool negative = false;
                for (std::size_t index = 0; index < vertices.size(); ++index) {
                    distances[index] = dot(
                        normal, subtract(vertices[index], vertices[first]));
                    positive = positive || distances[index] > plane_tolerance;
                    negative = negative || distances[index] < -plane_tolerance;
                }
                if (positive && negative) continue;
                std::vector<std::size_t> face;
                for (std::size_t index = 0; index < vertices.size(); ++index) {
                    if (std::abs(distances[index]) <= plane_tolerance)
                        face.push_back(index);
                }
                if (face.size() < 3 ||
                    std::find(faces.begin(), faces.end(), face) != faces.end())
                    continue;
                faces.push_back(face);

                Point3 face_center{};
                for (const std::size_t index : face) {
                    for (int axis = 0; axis < 3; ++axis)
                        face_center[static_cast<std::size_t>(axis)] +=
                            vertices[index][static_cast<std::size_t>(axis)] /
                            face.size();
                }
                Point3 first_axis = subtract(vertices[face[0]], face_center);
                const double first_length = norm(first_axis);
                if (first_length <= plane_tolerance) continue;
                for (double& value : first_axis) value /= first_length;
                const Point3 second_axis = cross(normal, first_axis);
                std::sort(face.begin(), face.end(), [&](std::size_t left, std::size_t right) {
                    const Point3 left_delta = subtract(vertices[left], face_center);
                    const Point3 right_delta = subtract(vertices[right], face_center);
                    const double left_angle = std::atan2(
                        dot(left_delta, second_axis), dot(left_delta, first_axis));
                    const double right_angle = std::atan2(
                        dot(right_delta, second_axis), dot(right_delta, first_axis));
                    return left_angle < right_angle;
                });
                for (std::size_t index = 1; index + 1 < face.size(); ++index) {
                    const ReferenceTetrahedron tetrahedron{{
                        center, vertices[face[0]], vertices[face[index]],
                        vertices[face[index + 1]],
                    }};
                    const Point3 edge0 = subtract(tetrahedron[1], tetrahedron[0]);
                    const Point3 edge1 = subtract(tetrahedron[2], tetrahedron[0]);
                    const Point3 edge2 = subtract(tetrahedron[3], tetrahedron[0]);
                    if (std::abs(dot(edge0, cross(edge1, edge2))) > 0.)
                        result.push_back(tetrahedron);
                }
            }
        }
    }
    return result;
}

Point3 map_reference_point(
    const std::array<Point3, 4>& physical, const Point3& reference) {
    Point3 result = physical[0];
    for (int axis = 0; axis < 3; ++axis) {
        for (int local = 1; local < 4; ++local) {
            result[static_cast<std::size_t>(axis)] +=
                reference[static_cast<std::size_t>(local - 1)] *
                (physical[static_cast<std::size_t>(local)]
                    [static_cast<std::size_t>(axis)] -
                 physical[0][static_cast<std::size_t>(axis)]);
        }
    }
    return result;
}

std::vector<ReferenceTetrahedron> cell_subtetrahedra(
    const std::array<double, 4>& signed_values, std::int8_t classification,
    bool inside, double tolerance) {
    const std::array<Point3, 4> canonical{{
        Point3{0., 0., 0.}, Point3{1., 0., 0.},
        Point3{0., 1., 0.}, Point3{0., 0., 1.},
    }};
    const std::int8_t full_label = inside ? 1 : 0;
    const std::int8_t empty_label = inside ? 0 : 1;
    if (classification == empty_label) return {};
    if (classification == full_label) return {{canonical}};
    return tetrahedralize_polytope(
        clipped_tetrahedron(signed_values, tolerance));
}

double distance(const Point& left, const Point& right) {
    return std::hypot(left[0] - right[0], left[1] - right[1]);
}

std::vector<Point> clipped_triangle(
    const std::array<double, 3>& values, double tolerance) {
    const std::array<Point, 3> canonical{{
        Point{0., 0.}, Point{1., 0.}, Point{0., 1.}
    }};
    std::vector<Point> polygon;
    for (int edge = 0; edge < 3; ++edge) {
        const int previous = (edge + 2) % 3;
        const bool previous_inside = values[previous] <= tolerance;
        const bool current_inside = values[edge] <= tolerance;
        if (previous_inside != current_inside) {
            const double fraction = values[previous] /
                (values[previous] - values[edge]);
            polygon.push_back({
                canonical[previous][0] + fraction *
                    (canonical[edge][0] - canonical[previous][0]),
                canonical[previous][1] + fraction *
                    (canonical[edge][1] - canonical[previous][1]),
            });
        }
        if (current_inside) polygon.push_back(canonical[edge]);
    }
    std::vector<Point> unique;
    for (const auto& point : polygon) {
        const bool duplicate = std::any_of(
            unique.begin(), unique.end(), [&](const Point& other) {
                return distance(point, other) <= 1.e-13;
            });
        if (!duplicate) unique.push_back(point);
    }
    return unique;
}

std::pair<std::vector<double>, std::vector<double>> gauss_legendre_unit(
    int count) {
    std::vector<double> points(static_cast<std::size_t>(count));
    std::vector<double> weights(static_cast<std::size_t>(count));
    const double pi = std::acos(-1.);
    for (int index = 0; index < (count + 1) / 2; ++index) {
        double root = std::cos(pi * (index + .75) / (count + .5));
        double derivative = 0.;
        for (int iteration = 0; iteration < 32; ++iteration) {
            double previous = 1.;
            double current = root;
            for (int degree = 2; degree <= count; ++degree) {
                const double next = ((2. * degree - 1.) * root * current -
                    (degree - 1.) * previous) / degree;
                previous = current;
                current = next;
            }
            const double polynomial = count == 1 ? root : current;
            const double prior = count == 1 ? 1. : previous;
            derivative = count * (root * polynomial - prior) /
                (root * root - 1.);
            const double step = polynomial / derivative;
            root -= step;
            if (std::abs(step) < 2.e-16) break;
        }
        const double weight = 1. / ((1. - root * root) * derivative * derivative);
        const double left = .5 * (1. - root);
        const double right = .5 * (1. + root);
        points[static_cast<std::size_t>(index)] = left;
        points[static_cast<std::size_t>(count - 1 - index)] = right;
        weights[static_cast<std::size_t>(index)] = weight;
        weights[static_cast<std::size_t>(count - 1 - index)] = weight;
    }
    return {points, weights};
}

struct Rule {
    std::vector<std::array<double, 3>> barycentric;
    std::vector<double> weights;
};

Rule triangle_rule(int intorder) {
    if (intorder == 1)
        return {{{{1. / 3., 1. / 3., 1. / 3.}}}, {0.5}};
    if (intorder == 2)
        return {{
            {{2. / 3., 1. / 6., 1. / 6.}},
            {{1. / 6., 2. / 3., 1. / 6.}},
            {{1. / 6., 1. / 6., 2. / 3.}},
        }, {1. / 6., 1. / 6., 1. / 6.}};
    const int count = std::max(2, static_cast<int>(std::ceil((intorder + 2.) / 2.)));
    const auto [points, weights] = gauss_legendre_unit(count);
    Rule result;
    result.barycentric.reserve(static_cast<std::size_t>(count * count));
    result.weights.reserve(static_cast<std::size_t>(count * count));
    for (int first = 0; first < count; ++first) {
        for (int second = 0; second < count; ++second) {
            const double x = points[static_cast<std::size_t>(first)];
            const double y = (1. - x) * points[static_cast<std::size_t>(second)];
            result.barycentric.push_back({1. - x - y, x, y});
            result.weights.push_back(
                weights[static_cast<std::size_t>(first)] *
                weights[static_cast<std::size_t>(second)] * (1. - x));
        }
    }
    return result;
}

py::tuple cut_triangle_quadrature(
    py::array_t<double, py::array::c_style | py::array::forcecast> coordinates,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> connectivity,
    py::array_t<double, py::array::c_style | py::array::forcecast> level_values,
    double tolerance, int intorder, bool inside) {
    const auto p = coordinates.request();
    const auto t = connectivity.request();
    const auto phi = level_values.request();
    if (p.ndim != 2 || p.shape[0] != 2 || t.ndim != 2 || t.shape[0] != 3 ||
        phi.ndim != 1 || phi.shape[0] != p.shape[1])
        throw std::invalid_argument("Tri3 cut quadrature expects 2D points and 3-node cells");
    if (intorder < 1) throw std::invalid_argument("intorder must be positive");

    const auto* point_data = static_cast<const double*>(p.ptr);
    const auto* cell_data = static_cast<const std::int64_t*>(t.ptr);
    const auto* phi_data = static_cast<const double*>(phi.ptr);
    const py::ssize_t nodes = p.shape[1];
    const py::ssize_t cells = t.shape[1];
    const double sign = inside ? 1. : -1.;
    const Rule rule = triangle_rule(intorder);
    std::vector<std::int64_t> offsets(static_cast<std::size_t>(cells + 1), 0);
    std::vector<double> output_points, output_reference, output_weights, output_normals;
    std::vector<std::int64_t> output_cells;

    {
    py::gil_scoped_release release;
    for (py::ssize_t cell = 0; cell < cells; ++cell) {
        std::array<std::int64_t, 3> vertex{};
        std::array<Point, 3> physical{};
        std::array<double, 3> values{};
        for (int local = 0; local < 3; ++local) {
            vertex[local] = cell_data[local * cells + cell];
            if (vertex[local] < 0 || vertex[local] >= nodes)
                throw std::invalid_argument("connectivity index is out of bounds");
            physical[local] = {
                point_data[vertex[local]], point_data[nodes + vertex[local]]
            };
            values[local] = sign * phi_data[vertex[local]];
        }
        const auto polygon = clipped_triangle(values, tolerance);
        const double j00 = physical[1][0] - physical[0][0];
        const double j01 = physical[2][0] - physical[0][0];
        const double j10 = physical[1][1] - physical[0][1];
        const double j11 = physical[2][1] - physical[0][1];
        const double determinant = j00 * j11 - j01 * j10;
        const double determinant_abs = std::abs(determinant);
        if (determinant_abs == 0.)
            throw std::invalid_argument("cut quadrature encountered a degenerate cell");
        const double dv0 = values[1] - values[0];
        const double dv1 = values[2] - values[0];
        double nx = (dv0 * j11 - dv1 * j10) / determinant;
        double ny = (j00 * dv1 - j01 * dv0) / determinant;
        const double normal_length = std::hypot(nx, ny);
        if (normal_length > 0.) { nx /= normal_length; ny /= normal_length; }
        else { nx = 0.; ny = 0.; }

        for (std::size_t triangle = 1; triangle + 1 < polygon.size(); ++triangle) {
            const std::array<Point, 3> subtriangle{{
                polygon[0], polygon[triangle], polygon[triangle + 1]
            }};
            const Point a{
                physical[0][0] + subtriangle[1][0] * j00 + subtriangle[1][1] * j01,
                physical[0][1] + subtriangle[1][0] * j10 + subtriangle[1][1] * j11
            };
            const Point b{
                physical[0][0] + subtriangle[2][0] * j00 + subtriangle[2][1] * j01,
                physical[0][1] + subtriangle[2][0] * j10 + subtriangle[2][1] * j11
            };
            const Point origin{
                physical[0][0] + subtriangle[0][0] * j00 + subtriangle[0][1] * j01,
                physical[0][1] + subtriangle[0][0] * j10 + subtriangle[0][1] * j11
            };
            const double subdet = std::abs(
                (a[0] - origin[0]) * (b[1] - origin[1]) -
                (b[0] - origin[0]) * (a[1] - origin[1]));
            for (std::size_t q = 0; q < rule.weights.size(); ++q) {
                const auto& bary = rule.barycentric[q];
                const Point reference{
                    bary[0] * subtriangle[0][0] + bary[1] * subtriangle[1][0] +
                        bary[2] * subtriangle[2][0],
                    bary[0] * subtriangle[0][1] + bary[1] * subtriangle[1][1] +
                        bary[2] * subtriangle[2][1]
                };
                output_reference.push_back(reference[0]);
                output_reference.push_back(reference[1]);
                output_points.push_back(
                    physical[0][0] + reference[0] * j00 + reference[1] * j01);
                output_points.push_back(
                    physical[0][1] + reference[0] * j10 + reference[1] * j11);
                output_weights.push_back(rule.weights[q] * subdet);
                output_normals.push_back(nx);
                output_normals.push_back(ny);
                output_cells.push_back(cell);
            }
        }
        offsets[static_cast<std::size_t>(cell + 1)] =
            static_cast<std::int64_t>(output_weights.size());
    }
    }

    const auto quadrature_points = static_cast<py::ssize_t>(output_weights.size());
    py::array_t<std::int64_t> cell_offsets(cells + 1);
    py::array_t<double> points({quadrature_points, py::ssize_t{2}});
    py::array_t<double> reference_points({quadrature_points, py::ssize_t{2}});
    py::array_t<double> weights(quadrature_points);
    py::array_t<std::int64_t> result_cells(quadrature_points);
    py::array_t<double> normals({quadrature_points, py::ssize_t{2}});
    std::copy(offsets.begin(), offsets.end(), cell_offsets.mutable_data());
    std::copy(output_points.begin(), output_points.end(), points.mutable_data());
    std::copy(output_reference.begin(), output_reference.end(), reference_points.mutable_data());
    std::copy(output_weights.begin(), output_weights.end(), weights.mutable_data());
    std::copy(output_cells.begin(), output_cells.end(), result_cells.mutable_data());
    std::copy(output_normals.begin(), output_normals.end(), normals.mutable_data());
    return py::make_tuple(
        cell_offsets, points, reference_points, weights, result_cells, normals);
}

py::tuple cut_tetrahedron_quadrature(
    py::array_t<double, py::array::c_style | py::array::forcecast> coordinates,
    py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> connectivity,
    py::array_t<double, py::array::c_style | py::array::forcecast> level_values,
    py::array_t<std::int8_t, py::array::c_style | py::array::forcecast> labels,
    double tolerance, int intorder, bool inside) {
    const auto p = coordinates.request();
    const auto t = connectivity.request();
    const auto phi = level_values.request();
    const auto cell_labels = labels.request();
    if (p.ndim != 2 || p.shape[0] != 3 || t.ndim != 2 || t.shape[0] != 4 ||
        phi.ndim != 1 || phi.shape[0] != p.shape[1] || cell_labels.ndim != 1 ||
        cell_labels.shape[0] != t.shape[1])
        throw std::invalid_argument(
            "Tet4 cut quadrature expects 3D points, 4-node cells, nodal values, and cell labels");
    if (intorder < 1)
        throw std::invalid_argument("intorder must be positive");

    const auto* point_data = static_cast<const double*>(p.ptr);
    const auto* cell_data = static_cast<const std::int64_t*>(t.ptr);
    const auto* phi_data = static_cast<const double*>(phi.ptr);
    const auto* label_data = static_cast<const std::int8_t*>(cell_labels.ptr);
    const py::ssize_t node_count = p.shape[1];
    const py::ssize_t cell_count = t.shape[1];
    const double sign = inside ? 1. : -1.;
    const auto rule = tetrahedron_rule(intorder);
    std::vector<std::int64_t> offsets(
        static_cast<std::size_t>(cell_count + 1), 0);
    std::size_t total_quadrature_points = 0;

    const auto physical_cell = [&](py::ssize_t cell) {
        std::array<std::int64_t, 4> indices{};
        std::array<Point3, 4> physical{};
        std::array<double, 4> values{};
        for (int local = 0; local < 4; ++local) {
            const auto node = cell_data[local * cell_count + cell];
            if (node < 0 || node >= node_count)
                throw std::invalid_argument("connectivity index is out of bounds");
            indices[static_cast<std::size_t>(local)] = node;
            for (int axis = 0; axis < 3; ++axis) {
                physical[static_cast<std::size_t>(local)]
                    [static_cast<std::size_t>(axis)] =
                    point_data[axis * node_count + node];
            }
            values[static_cast<std::size_t>(local)] =
                sign * phi_data[node];
        }
        return std::make_pair(physical, values);
    };

    {
        py::gil_scoped_release release;
        for (py::ssize_t cell = 0; cell < cell_count; ++cell) {
            const auto [physical, values] = physical_cell(cell);
            (void)physical;
            const auto subtetrahedra = cell_subtetrahedra(
                values, label_data[cell], inside, tolerance);
            total_quadrature_points += subtetrahedra.size() * rule.size();
            offsets[static_cast<std::size_t>(cell + 1)] =
                static_cast<std::int64_t>(total_quadrature_points);
        }
    }

    const auto quadrature_count = static_cast<py::ssize_t>(
        total_quadrature_points);
    py::array_t<std::int64_t> cell_offsets(cell_count + 1);
    py::array_t<double> points({quadrature_count, py::ssize_t{3}});
    py::array_t<double> reference_points({quadrature_count, py::ssize_t{3}});
    py::array_t<double> weights(quadrature_count);
    py::array_t<std::int64_t> result_cells(quadrature_count);
    py::array_t<double> normals({quadrature_count, py::ssize_t{3}});
    std::copy(offsets.begin(), offsets.end(), cell_offsets.mutable_data());

    auto* output_points = points.mutable_data();
    auto* output_reference = reference_points.mutable_data();
    auto* output_weights = weights.mutable_data();
    auto* output_cells = result_cells.mutable_data();
    auto* output_normals = normals.mutable_data();
    {
        py::gil_scoped_release release;
        for (py::ssize_t cell = 0; cell < cell_count; ++cell) {
            const auto [physical, values] = physical_cell(cell);
            const auto subtetrahedra = cell_subtetrahedra(
                values, label_data[cell], inside, tolerance);
            const Point3 edge0 = subtract(physical[1], physical[0]);
            const Point3 edge1 = subtract(physical[2], physical[0]);
            const Point3 edge2 = subtract(physical[3], physical[0]);
            const double determinant = dot(edge0, cross(edge1, edge2));
            if (std::abs(determinant) <= std::numeric_limits<double>::min())
                throw std::invalid_argument(
                    "cut quadrature encountered a degenerate tetrahedron");
            const Point3 dual0 = cross(edge1, edge2);
            const Point3 dual1 = cross(edge2, edge0);
            const Point3 dual2 = cross(edge0, edge1);
            Point3 normal{};
            for (int axis = 0; axis < 3; ++axis) {
                normal[static_cast<std::size_t>(axis)] = (
                    (values[1] - values[0]) * dual0[static_cast<std::size_t>(axis)] +
                    (values[2] - values[0]) * dual1[static_cast<std::size_t>(axis)] +
                    (values[3] - values[0]) * dual2[static_cast<std::size_t>(axis)]) /
                    determinant;
            }
            const double normal_length = norm(normal);
            if (normal_length > 0.) {
                for (double& component : normal) component /= normal_length;
            }
            std::size_t output_index = static_cast<std::size_t>(
                offsets[static_cast<std::size_t>(cell)]);
            for (const auto& subtetrahedron : subtetrahedra) {
                std::array<Point3, 4> physical_subtetrahedron{};
                for (int local = 0; local < 4; ++local) {
                    physical_subtetrahedron[static_cast<std::size_t>(local)] =
                        map_reference_point(
                            physical,
                            subtetrahedron[static_cast<std::size_t>(local)]);
                }
                const Point3 subedge0 = subtract(
                    physical_subtetrahedron[1], physical_subtetrahedron[0]);
                const Point3 subedge1 = subtract(
                    physical_subtetrahedron[2], physical_subtetrahedron[0]);
                const Point3 subedge2 = subtract(
                    physical_subtetrahedron[3], physical_subtetrahedron[0]);
                const double subdeterminant = std::abs(
                    dot(subedge0, cross(subedge1, subedge2)));
                if (subdeterminant == 0.) continue;
                for (const auto& [barycentric, canonical_weight] : rule) {
                    Point3 reference{};
                    for (int local = 0; local < 4; ++local) {
                        for (int axis = 0; axis < 3; ++axis) {
                            reference[static_cast<std::size_t>(axis)] +=
                                barycentric[static_cast<std::size_t>(local)] *
                                subtetrahedron[static_cast<std::size_t>(local)]
                                    [static_cast<std::size_t>(axis)];
                        }
                    }
                    const Point3 point = map_reference_point(physical, reference);
                    for (int axis = 0; axis < 3; ++axis) {
                        output_points[output_index * 3 + axis] =
                            point[static_cast<std::size_t>(axis)];
                        output_reference[output_index * 3 + axis] =
                            reference[static_cast<std::size_t>(axis)];
                        output_normals[output_index * 3 + axis] =
                            normal[static_cast<std::size_t>(axis)];
                    }
                    output_weights[output_index] =
                        canonical_weight * subdeterminant;
                    output_cells[output_index] = cell;
                    ++output_index;
                }
            }
        }
    }
    return py::make_tuple(
        cell_offsets, points, reference_points, weights, result_cells, normals);
}

}  // namespace

namespace native_fem {

void bind_cut_quadrature(py::module_& module) {
    module.def("cut_triangle_quadrature", &cut_triangle_quadrature,
        py::arg("coordinates"), py::arg("connectivity"),
        py::arg("level_values"), py::arg("tolerance"), py::arg("intorder"),
        py::arg("inside"));
    module.def("cut_tetrahedron_quadrature", &cut_tetrahedron_quadrature,
        py::arg("coordinates"), py::arg("connectivity"),
        py::arg("level_values"), py::arg("classification_labels"),
        py::arg("tolerance"), py::arg("intorder"), py::arg("inside"));
}

}  // namespace native_fem
