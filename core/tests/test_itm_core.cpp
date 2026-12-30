#include "itm/c_api.h"
#include "itm/geometry.hpp"
#include "itm/solver.hpp"

#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void expect_near(double actual, double expected, double tol, const std::string& label) {
    const double err = std::fabs(actual - expected);
    if (err > tol || std::isnan(actual)) {
        std::cerr << "[FAIL] " << label << ": actual=" << actual
                  << " expected=" << expected << " err=" << err << " tol=" << tol << "\n";
        ++g_failures;
    } else {
        std::cout << "[PASS] " << label << " (err=" << err << ")\n";
    }
}

void test_geometry_identities(const std::string& name, const itm::ConduitGeometry& g) {
    const double eps = 1e-6 * g.height;
    double max_roundtrip = 0.0;
    double max_di1_err = 0.0;
    double max_da_err = 0.0;

    for (int i = 1; i < 40; ++i) {
        const double h = (static_cast<double>(i) / 40.0) * g.height;
        const double A = g.area_from_depth(h);
        const double h_back = g.depth_from_area(A);
        max_roundtrip = std::max(max_roundtrip, std::fabs(h_back - h));

        const double dI1_dh = (g.i1_from_depth(h + eps) - g.i1_from_depth(h - eps)) / (2.0 * eps);
        max_di1_err = std::max(max_di1_err, std::fabs(dI1_dh - A));

        const double dA_dh = (g.area_from_depth(h + eps) - g.area_from_depth(h - eps)) / (2.0 * eps);
        max_da_err = std::max(max_da_err, std::fabs(dA_dh - g.top_width(h)));
    }

    expect_near(max_roundtrip, 0.0, 1e-11, name + " h(A(h)) round-trip");
    expect_near(max_di1_err, 0.0, 1e-6, name + " dI1/dh == A(h)");
    expect_near(max_da_err, 0.0, 1e-4, name + " dA/dh == T(h)");
}

void test_lake_at_rest(
    const std::string& name,
    const itm::ConduitGeometry& geom,
    double slope,
    double wse) {

    itm::PipeConfig cfg;
    cfg.geometry = geom;
    cfg.length = 100.0;
    cfg.slope = slope;
    cfg.manning_n = 0.013;
    cfg.wave_speed_a = 1000.0;
    cfg.cfl = 0.8;
    cfg.num_cells = 100;
    cfg.left_bc = {itm::BoundaryType::ReflectiveWall, 0.0};
    cfg.right_bc = {itm::BoundaryType::ReflectiveWall, 0.0};

    itm::PipeSolver solver(cfg);
    solver.initialize_lake_at_rest(wse);
    const auto stats = solver.run_until(2.0);

    const auto& st = solver.state();
    const auto hgl = solver.hydraulic_grade_line();
    double max_u = 0.0;
    double max_hgl_err = 0.0;
    for (int i = 0; i < cfg.num_cells; ++i) {
        if (st.A[i] > cfg.dry_area_eps) {
            max_u = std::max(max_u, std::fabs(st.Q[i] / st.A[i]));
            max_hgl_err = std::max(max_hgl_err, std::fabs(hgl[i] - wse));
        }
    }

    const double hgl_tol = (wse > geom.height) ? 1e-10 : 1e-12;
    expect_near(max_u, 0.0, 1e-12, name + " max |u|");
    expect_near(max_hgl_err, 0.0, hgl_tol, name + " max |HGL - WSE|");
    expect_near(stats.mass_balance_error_rel, 0.0, 1e-12, name + " rel mass error");
}

void test_joukowsky_water_hammer() {
    itm::PipeConfig cfg;
    cfg.geometry = itm::ConduitGeometry::circular(1.0);
    cfg.length = 1000.0;
    cfg.slope = 0.0;
    cfg.manning_n = 0.0;  // Frictionless analytical comparison
    cfg.wave_speed_a = 1000.0;
    cfg.cfl = 0.9;
    cfg.num_cells = 200;
    cfg.left_bc = {itm::BoundaryType::ConstantDepth, 50.0};   // Upstream reservoir H0 = 50 m
    cfg.right_bc = {itm::BoundaryType::ReflectiveWall, 0.0};  // Instantaneous downstream valve closure

    const double u0 = 1.0;  // Initial steady velocity 1 m/s
    const double A0 = cfg.geometry.area_from_piezometric_depth(50.0, cfg.wave_speed_a);
    const double Q0 = A0 * u0;

    itm::PipeSolver solver(cfg);
    solver.initialize_uniform(50.0, Q0);
    // Run to t = 0.5 s (wave travels 500 m upstream from valve at x=1000m)
    const auto stats = solver.run_until(0.5);
    const auto y = solver.piezometric_depths();

    const double expected_surge = cfg.wave_speed_a * u0 / itm::kGravity;  // ~101.97 m
    const double expected_head = 50.0 + expected_surge;
    const double valve_head = y[cfg.num_cells - 1];

    expect_near(valve_head, expected_head, 0.25, "Joukowsky valve head surge (a=1000 m/s)");
    expect_near(stats.mass_balance_error_rel, 0.0, 1e-12, "Joukowsky rel mass conservation");
}

void test_c_api_smoke() {
    ItmSolverHandle* h = itm_solver_create(
        ITM_SHAPE_RECTANGULAR, 2.0, 1.5, 0.0, 1,
        100.0, 0.002, 0.013, 1000.0, 0.8, 50);
    if (!h) {
        std::cerr << "[FAIL] C API solver create returned null\n";
        ++g_failures;
        return;
    }
    itm_solver_set_bcs(h, ITM_BC_REFLECTIVE_WALL, 0.0, ITM_BC_REFLECTIVE_WALL, 0.0);
    itm_solver_init_lake_at_rest(h, 1.0);
    ItmSimResult res{};
    const int rc = itm_solver_run_until(h, 1.0, 100000, 0, &res);
    itm_solver_destroy(h);
    expect_near(static_cast<double>(rc), 0.0, 0.0, "C API run return code");
    expect_near(res.mass_balance_error_rel, 0.0, 1e-12, "C API lake-at-rest mass error");
}

}  // namespace

int main() {
    std::cout << "=== Hydraulic Master ITM Core Unit & Physics Verification ===\n";

    test_geometry_identities("Circular(D=1.2)", itm::ConduitGeometry::circular(1.2));
    test_geometry_identities("Rectangular(2.0x1.5)", itm::ConduitGeometry::rectangular(2.0, 1.5));
    test_geometry_identities("Trapezoidal(1.0,1.5,m=0.5)", itm::ConduitGeometry::trapezoidal(1.0, 1.5, 0.5));
    const auto egg_18 = itm::ConduitGeometry::egg_shaped(1.8);
    const auto horse_20 = itm::ConduitGeometry::horseshoe(2.0);
    test_geometry_identities("EggShaped(H=1.8)", egg_18);
    test_geometry_identities("Horseshoe(D=2.0)", horse_20);

    // Exact municipal standard full areas vs EPA-SWMM xsect.c (DIN-4263 Egg: 0.5105*H^2, USBR Horseshoe: 0.8293*D^2)
    expect_near(egg_18.full_area / (1.8 * 1.8), 0.5105, 0.0005, "DIN-4263 Egg A_full / H^2 == 0.5105");
    expect_near(horse_20.full_area / (2.0 * 2.0), 0.8293, 0.0005, "USBR Horseshoe A_full / D^2 == 0.8293");

    // Free-surface sloped lake-at-rest across shapes
    test_lake_at_rest("Sloped Circular Free-Surface", itm::ConduitGeometry::circular(1.2), 0.005, 0.9);
    test_lake_at_rest("Sloped Rectangular Free-Surface", itm::ConduitGeometry::rectangular(2.0, 1.5), 0.005, 1.1);
    test_lake_at_rest("Sloped Egg Free-Surface", egg_18, 0.005, 1.2);
    // Wet-dry sloped shore at rest
    test_lake_at_rest("Sloped Circular Wet-Dry Shore", itm::ConduitGeometry::circular(1.2), 0.01, 0.5);
    // Mixed-flow (part free-surface, part pressurized) sloped pipe at rest
    test_lake_at_rest("Sloped Circular Mixed-Flow Rest", itm::ConduitGeometry::circular(1.0), 0.01, 1.4);
    test_lake_at_rest("Sloped Box Mixed-Flow Rest", itm::ConduitGeometry::rectangular(2.0, 1.0), 0.01, 1.4);

    // 2nd-order well-balanced MUSCL + SSP-RK2 sloped lake-at-rest check
    {
        itm::PipeConfig cfg;
        cfg.geometry = itm::ConduitGeometry::circular(1.2);
        cfg.length = 100.0;
        cfg.slope = 0.005;
        cfg.manning_n = 0.013;
        cfg.wave_speed_a = 1000.0;
        cfg.cfl = 0.5;
        cfg.num_cells = 100;
        cfg.spatial_order = 2;
        cfg.left_bc = {itm::BoundaryType::ReflectiveWall, 0.0};
        cfg.right_bc = {itm::BoundaryType::ReflectiveWall, 0.0};
        itm::PipeSolver solver(cfg);
        solver.initialize_lake_at_rest(0.9);
        const auto stats = solver.run_until(2.0);
        const auto& st = solver.state();
        const auto hgl = solver.hydraulic_grade_line();
        double max_u = 0.0, max_hgl_err = 0.0;
        for (int i = 0; i < cfg.num_cells; ++i) {
            if (st.A[i] > cfg.dry_area_eps) {
                max_u = std::max(max_u, std::fabs(st.Q[i] / st.A[i]));
                max_hgl_err = std::max(max_hgl_err, std::fabs(hgl[i] - 0.9));
            }
        }
        expect_near(max_u, 0.0, 1e-12, "2nd-Order MUSCL Sloped Circular Rest max |u|");
        expect_near(max_hgl_err, 0.0, 1e-12, "2nd-Order MUSCL Sloped Circular Rest max |HGL - WSE|");
        expect_near(stats.mass_balance_error_rel, 0.0, 1e-12, "2nd-Order MUSCL Sloped Circular Rest mass");
    }

    test_joukowsky_water_hammer();

    // Sealed sub-atmospheric siphon lake-at-rest (negative gauge pressure down to -5 m, no cavitation)
    {
        itm::PipeConfig cfg;
        cfg.geometry = itm::ConduitGeometry::circular(1.0);
        cfg.cavitation = {itm::CavitationModel::BarotropicHEM, -10.0, 5.0};
        cfg.length = 100.0;
        cfg.slope = -0.08;  // Upward slope: z rises from 0 m to +8 m
        cfg.manning_n = 0.013;
        cfg.wave_speed_a = 1000.0;
        cfg.cfl = 0.8;
        cfg.num_cells = 80;
        cfg.left_bc = {itm::BoundaryType::ReflectiveWall, 0.0};
        cfg.right_bc = {itm::BoundaryType::ReflectiveWall, 0.0};
        itm::PipeSolver solver(cfg);
        solver.initialize_lake_at_rest(3.0);  // Summit at z=8m has y = -5m (sub-atmospheric vacuum!)
        const auto stats = solver.run_until(0.5);
        const auto& st = solver.state();
        const auto hgl = solver.hydraulic_grade_line();
        double max_u = 0.0, max_hgl_err = 0.0;
        for (int i = 0; i < cfg.num_cells; ++i) {
            max_u = std::max(max_u, std::fabs(st.Q[i] / st.A[i]));
            max_hgl_err = std::max(max_hgl_err, std::fabs(hgl[i] - 3.0));
        }
        expect_near(max_u, 0.0, 1e-12, "Sealed Sub-Atm Siphon Rest max |u|");
        expect_near(max_hgl_err, 0.0, 1e-10, "Sealed Sub-Atm Siphon Rest max |HGL - 3.0|");
        expect_near(stats.max_vapor_fraction_ever, 0.0, 0.0, "Sealed Sub-Atm Siphon no cavitation");
        expect_near(stats.mass_balance_error_rel, 0.0, 1e-12, "Sealed Sub-Atm Siphon mass");
    }

    // Bergant-Simpson-scale column separation & cavity collapse smoke test
    {
        itm::PipeConfig cfg;
        cfg.geometry = itm::ConduitGeometry::circular(0.0221);
        cfg.cavitation = {itm::CavitationModel::BarotropicHEM, -10.0, 5.0};
        cfg.length = 37.23;
        cfg.slope = -0.0545;
        cfg.manning_n = 0.0088;
        cfg.wave_speed_a = 1319.0;
        cfg.cfl = 0.9;
        cfg.num_cells = 64;
        cfg.pressurization_stencil = 0;
        cfg.left_bc = {itm::BoundaryType::ConstantDepth, 22.0};
        cfg.right_bc = {itm::BoundaryType::ReflectiveWall, 0.0};
        itm::PipeSolver solver(cfg);
        const double A0 = cfg.geometry.area_from_piezometric_depth_cav(22.0, cfg.wave_speed_a, cfg.cavitation);
        solver.initialize_uniform(22.0, A0 * 0.30);
        const auto stats = solver.run_until(0.30);
        const bool formed_cavity = (stats.max_vapor_fraction_ever > 1e-4) && (stats.min_head_ever <= -9.5);
        expect_near(formed_cavity ? 1.0 : 0.0, 1.0, 0.0, "Bergant-Simpson v0=0.30 column separation triggered");
        expect_near(stats.mass_balance_error_rel, 0.0, 1e-12, "Bergant-Simpson v0=0.30 rel mass conservation");
    }

    test_c_api_smoke();

    if (g_failures > 0) {
        std::cerr << "\nTOTAL FAILURES: " << g_failures << "\n";
        return 1;
    }
    std::cout << "\nALL CORE UNIT & PHYSICS CHECKS PASSED.\n";
    return 0;
}
