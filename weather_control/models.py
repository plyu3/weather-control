"""The Lorenz-63 and Holton-Mass equations in Python.

build.py writes the Holton-Mass parameters made here into a C header, and the tests compare the C code
(csrc/rc_core.c), which does all the runs, with these functions. The Holton-Mass discretization follows Finkel et al.
(2021): 25 interior levels between 0 and 70 km above the tropopause, lengths scaled by 2.5e5 m and times by one day.
"""

from dataclasses import dataclass

import numpy as np

LORENZ63_SIGMA = 10.0
LORENZ63_RHO = 28.0
LORENZ63_BETA = 8.0 / 3.0
EARTH_RADIUS = 6370.0e3  # m
EARTH_ROTATION_RATE = 2.0 * np.pi / (24.0 * 3600.0)  # 1/s
GRAVITY = 9.82  # m/s^2
CENTRAL_LATITUDE = np.pi / 3.0  # radians (60 degrees north)
ZONAL_WAVENUMBER = 2  # waves around a latitude circle
MERIDIONAL_WAVENUMBER = 3
MERIDIONAL_PROJECTION = 8.0 / (3.0 * np.pi)
BOTTOM_HEIGHT = 0.0  # m, the tropopause
TOP_HEIGHT = 70.0e3  # m
SCALE_HEIGHT = 7.0e3  # m
BUOYANCY_FREQUENCY_SQUARED = 4.0e-4  # 1/s^2
RADIATIVE_WIND_AT_BOTTOM = 10.0  # m/s
RADIATIVE_WIND_SHEAR = 1.5  # m/s per km
LENGTH_SCALE = 2.5e5  # m
TIME_SCALE = 24.0 * 3600.0  # s (one day)
REFERENCE_HEIGHT = 30.0  # km, where the regime diagnostic is read


def runge_kutta_step(tendency, state, time_step):
    """Return the state after one fourth-order Runge-Kutta step.

    Args:
        tendency: function mapping a state (numpy array) to its time derivative.
        state: numpy array, the state before the step.
        time_step: float, length of the step in the model's time units.

    Returns:
        numpy array with the shape of `state`.
    """
    slope_1 = tendency(state)
    slope_2 = tendency(state + 0.5 * time_step * slope_1)
    slope_3 = tendency(state + 0.5 * time_step * slope_2)
    slope_4 = tendency(state + time_step * slope_3)
    return state + (time_step / 6.0) * (slope_1 + 2.0 * slope_2 + 2.0 * slope_3 + slope_4)


def lorenz63_tendency(state):
    """Return the Lorenz-63 time derivative of a state (x, y, z), or of each state in an array of shape (..., 3)."""
    state = np.asarray(state)
    x, y, z = state[..., 0], state[..., 1], state[..., 2]
    return np.stack(
        [
            LORENZ63_SIGMA * (y - x),
            x * (LORENZ63_RHO - z) - y,
            x * y - LORENZ63_BETA * z,
        ],
        axis=-1,
    )


@dataclass(frozen=True)
class HoltonMassParameters:
    """Nondimensional constants and matrices of the discretized Holton-Mass model.

    A state has shape (3 * levels,) and holds, in this order, the real part of the
    wave streamfunction, its imaginary part, and the zonal-mean zonal wind, each at
    the `levels` interior heights.
    """

    levels: int
    reference_level: int  # index of the level nearest 30 km
    wind_scale: float  # m/s per nondimensional wind unit
    forcing_matrix: np.ndarray  # F, (3 * levels, 3)
    wave_first_derivative: np.ndarray
    wave_second_derivative: np.ndarray
    wave_first_boundary_term: np.ndarray
    wave_second_boundary_term: np.ndarray
    wind_first_derivative: np.ndarray
    wind_second_derivative: np.ndarray
    wind_first_boundary_term: np.ndarray
    wind_second_boundary_term: np.ndarray
    wave_operator_inverse: np.ndarray
    wind_operator_inverse: np.ndarray
    cooling_rate: np.ndarray
    cooling_rate_gradient: np.ndarray
    cooling_gradient_minus_rate: np.ndarray
    wave_damping_rate: np.ndarray
    wind_relaxation_forcing: np.ndarray
    wave_rotation_rate: float
    wave_wind_coupling: float
    mean_flow_factor: float
    wave_flux_factor: np.ndarray


def vertical_difference_matrices(levels, spacing, lower_boundary, upper_boundary):
    """Return centred first- and second-derivative matrices on the interior levels.

    The four returned arrays satisfy
    first derivative = first @ field + first_boundary @ boundary_values and
    second derivative = second @ field + second_boundary @ boundary_values,
    where `boundary_values` holds the field value at a "dirichlet" boundary and the
    field derivative at a "neumann" boundary, bottom first.

    Args:
        levels: int, number of interior levels (at least 2).
        spacing: float, distance between levels in nondimensional height.
        lower_boundary: "dirichlet" or "neumann".
        upper_boundary: "dirichlet" or "neumann".

    Returns:
        tuple (first, second, first_boundary, second_boundary) of numpy arrays with
        shapes (levels, levels), (levels, levels), (levels, 2), (levels, 2).

    Raises:
        ValueError: if a boundary type is not "dirichlet" or "neumann".
    """
    first = np.zeros((levels, levels))
    second = np.zeros((levels, levels))
    first_boundary = np.zeros((levels, 2))
    second_boundary = np.zeros((levels, 2))

    interior = np.arange(1, levels - 1)
    first[interior, interior + 1] = 1.0 / (2.0 * spacing)
    first[interior, interior - 1] = -1.0 / (2.0 * spacing)
    second[interior, interior] = -2.0 / spacing**2
    second[interior, interior + 1] = 1.0 / spacing**2
    second[interior, interior - 1] = 1.0 / spacing**2

    if lower_boundary == "dirichlet":
        first[0, 1] = 1.0 / (2.0 * spacing)
        first_boundary[0, 0] = -1.0 / (2.0 * spacing)
        second[0, 0], second[0, 1] = -2.0 / spacing**2, 1.0 / spacing**2
        second_boundary[0, 0] = 1.0 / spacing**2
    elif lower_boundary == "neumann":
        first[0, 0], first[0, 1] = -2.0 / (3.0 * spacing), 2.0 / (3.0 * spacing)
        first_boundary[0, 0] = 1.0 / 3.0
        second[0, 0], second[0, 1] = -1.0 / (1.5 * spacing**2), 1.0 / (1.5 * spacing**2)
        second_boundary[0, 0] = -1.0 / (1.5 * spacing)
    else:
        raise ValueError(f"lower_boundary must be 'dirichlet' or 'neumann', got {lower_boundary!r}")

    last = levels - 1
    if upper_boundary == "dirichlet":
        first[last, last - 1] = -1.0 / (2.0 * spacing)
        first_boundary[last, 1] = 1.0 / (2.0 * spacing)
        second[last, last - 1], second[last, last] = 1.0 / spacing**2, -2.0 / spacing**2
        second_boundary[last, 1] = 1.0 / spacing**2
    elif upper_boundary == "neumann":
        first[last, last - 1], first[last, last] = -2.0 / (3.0 * spacing), 2.0 / (3.0 * spacing)
        first_boundary[last, 1] = 1.0 / 3.0
        second[last, last - 1], second[last, last] = 1.0 / (1.5 * spacing**2), -1.0 / (1.5 * spacing**2)
        second_boundary[last, 1] = 1.0 / (1.5 * spacing)
    else:
        raise ValueError(f"upper_boundary must be 'dirichlet' or 'neumann', got {upper_boundary!r}")

    return first, second, first_boundary, second_boundary


def holton_mass_forcing_matrix(levels, forcing_modes, noise_amplitude, all_heights):
    """Return the matrix F that maps the three noise values to a state increment.

    Only the wind block is nonzero. Column j is a vertical sine mode,
    sin((j + 1/2) * pi * height / top height), sampled at the interior levels.

    Args:
        levels: int, number of interior levels.
        forcing_modes: int, number of vertical modes (columns).
        noise_amplitude: float, wind forcing in m/s per square root of a day.
        all_heights: numpy array of the nondimensional heights including both
            boundaries, shape (levels + 2,).

    Returns:
        numpy array of shape (3 * levels, forcing_modes), nondimensional.
    """
    amplitude = noise_amplitude * np.sqrt(TIME_SCALE**3 / LENGTH_SCALE**2 / (3600.0 * 24.0))
    matrix = np.zeros((3 * levels, forcing_modes))
    for mode in range(forcing_modes):
        profile = np.sin((mode + 0.5) * np.pi * all_heights / all_heights[-1])[1:-1]
        matrix[2 * levels :, mode] = amplitude * profile
    return matrix


def make_holton_mass_parameters(
    topography_height=38.5,
    noise_amplitude=1.0,
    vertical_intervals=26,
    forcing_modes=3,
):
    """Return the Holton-Mass parameters used throughout this repository.

    Args:
        topography_height: float, height in metres of the topography that forces
            the wave at the lower boundary (default 38.5).
        noise_amplitude: float, stochastic wind forcing in m/s per square root of a
            day (default 1.0).
        vertical_intervals: int, number of intervals between 0 and 70 km
            (default 26, which gives 25 interior levels).
        forcing_modes: int, number of vertical modes of the noise (default 3).

    Returns:
        HoltonMassParameters.
    """
    levels = vertical_intervals - 1
    heights_meters = np.linspace(BOTTOM_HEIGHT, TOP_HEIGHT, vertical_intervals + 1)
    all_heights = heights_meters / SCALE_HEIGHT
    spacing = (TOP_HEIGHT - BOTTOM_HEIGHT) / vertical_intervals / SCALE_HEIGHT

    coriolis = 2.0 * EARTH_ROTATION_RATE * np.sin(CENTRAL_LATITUDE)
    coriolis_gradient = 2.0 * EARTH_ROTATION_RATE * np.cos(CENTRAL_LATITUDE) / EARTH_RADIUS
    zonal_wavenumber_per_meter = ZONAL_WAVENUMBER / (EARTH_RADIUS * np.cos(CENTRAL_LATITUDE))
    meridional_wavenumber_per_meter = MERIDIONAL_WAVENUMBER / EARTH_RADIUS
    cooling_per_second = (1.5 + np.tanh((heights_meters / 1000.0 - 25.0) / 7.0)) * 1.0e-6
    cooling_gradient_per_second_meter = 1.0e-6 / 7000.0 / np.cosh((heights_meters / 1000.0 - 25.0) / 7.0) ** 2
    radiative_wind_meters_per_second = RADIATIVE_WIND_AT_BOTTOM + RADIATIVE_WIND_SHEAR * heights_meters / 1000.0
    radiative_shear_per_second = RADIATIVE_WIND_SHEAR / 1000.0 * np.ones(vertical_intervals + 1)
    radiative_curvature = np.zeros(vertical_intervals + 1)
    boundary_streamfunction = GRAVITY * topography_height / coriolis

    stratification = BUOYANCY_FREQUENCY_SQUARED * SCALE_HEIGHT**2 / (coriolis**2 * LENGTH_SCALE**2)
    zonal_wavenumber = zonal_wavenumber_per_meter * LENGTH_SCALE
    meridional_wavenumber = meridional_wavenumber_per_meter * LENGTH_SCALE
    beta = coriolis_gradient * TIME_SCALE * LENGTH_SCALE
    all_cooling = cooling_per_second * TIME_SCALE
    all_cooling_gradient = cooling_gradient_per_second_meter * TIME_SCALE * SCALE_HEIGHT
    all_radiative_wind = radiative_wind_meters_per_second * TIME_SCALE / LENGTH_SCALE
    all_radiative_shear = radiative_shear_per_second * TIME_SCALE * SCALE_HEIGHT / LENGTH_SCALE
    all_radiative_curvature = radiative_curvature * TIME_SCALE * SCALE_HEIGHT**2 / LENGTH_SCALE
    lower_boundary_streamfunction = boundary_streamfunction * TIME_SCALE / LENGTH_SCALE**2

    cooling_rate = all_cooling[1:-1]
    cooling_rate_gradient = all_cooling_gradient[1:-1]
    heights = all_heights[1:-1]

    wave_first, wave_second, wave_first_boundary, wave_second_boundary = vertical_difference_matrices(
        levels, spacing, "dirichlet", "dirichlet"
    )
    wind_first, wind_second, wind_first_boundary, wind_second_boundary = vertical_difference_matrices(
        levels, spacing, "dirichlet", "neumann"
    )
    wave_operator = wave_second - (stratification * (zonal_wavenumber**2 + meridional_wavenumber**2) + 0.25) * np.eye(
        levels
    )
    wind_operator = wind_second - wind_first - stratification * meridional_wavenumber**2 * np.eye(levels)
    wind_boundary_values = np.array([all_radiative_wind[0], all_radiative_shear[-1]])

    return HoltonMassParameters(
        levels=levels,
        reference_level=int(np.argmin(np.abs(heights_meters[1:-1] / 1000.0 - REFERENCE_HEIGHT))),
        wind_scale=LENGTH_SCALE / TIME_SCALE,
        forcing_matrix=holton_mass_forcing_matrix(levels, forcing_modes, noise_amplitude, all_heights),
        wave_first_derivative=wave_first,
        wave_second_derivative=wave_second,
        wave_first_boundary_term=lower_boundary_streamfunction * wave_first_boundary[:, 0],
        wave_second_boundary_term=lower_boundary_streamfunction * wave_second_boundary[:, 0],
        wind_first_derivative=wind_first,
        wind_second_derivative=wind_second,
        wind_first_boundary_term=wind_first_boundary @ wind_boundary_values,
        wind_second_boundary_term=wind_second_boundary @ wind_boundary_values,
        wave_operator_inverse=np.linalg.inv(wave_operator),
        wind_operator_inverse=np.linalg.inv(wind_operator),
        cooling_rate=cooling_rate,
        cooling_rate_gradient=cooling_rate_gradient,
        cooling_gradient_minus_rate=cooling_rate_gradient - cooling_rate,
        wave_damping_rate=cooling_rate / 4.0 - cooling_rate_gradient / 2.0,
        wind_relaxation_forcing=(cooling_rate_gradient - cooling_rate) * all_radiative_shear[1:-1]
        + cooling_rate * all_radiative_curvature[1:-1],
        wave_rotation_rate=float(stratification * zonal_wavenumber * beta),
        wave_wind_coupling=float(zonal_wavenumber * MERIDIONAL_PROJECTION),
        mean_flow_factor=float(stratification * zonal_wavenumber**2 + 0.25),
        wave_flux_factor=MERIDIONAL_PROJECTION * zonal_wavenumber * meridional_wavenumber**2 / 2.0 * np.exp(heights),
    )


def holton_mass_tendency(parameters, state):
    """Return the Holton-Mass time derivative of one state, without noise.

    Args:
        parameters: HoltonMassParameters.
        state: numpy array of shape (3 * levels,).

    Returns:
        numpy array of shape (3 * levels,), per day.
    """
    levels = parameters.levels
    real_wave = state[:levels]
    imaginary_wave = state[levels : 2 * levels]
    wind = state[2 * levels :]

    real_wave_slope = parameters.wave_first_derivative @ real_wave + parameters.wave_first_boundary_term
    real_wave_curvature = parameters.wave_second_derivative @ real_wave + parameters.wave_second_boundary_term
    imaginary_wave_slope = parameters.wave_first_derivative @ imaginary_wave
    imaginary_wave_curvature = parameters.wave_second_derivative @ imaginary_wave
    wind_slope = parameters.wind_first_derivative @ wind + parameters.wind_first_boundary_term
    wind_curvature = parameters.wind_second_derivative @ wind + parameters.wind_second_boundary_term

    mean_flow_term = parameters.mean_flow_factor * wind - wind_slope + wind_curvature
    real_wave_forcing = (
        parameters.wave_damping_rate * real_wave
        + parameters.wave_rotation_rate * imaginary_wave
        - parameters.cooling_rate_gradient * real_wave_slope
        - parameters.cooling_rate * real_wave_curvature
        - parameters.wave_wind_coupling * imaginary_wave * mean_flow_term
        + parameters.wave_wind_coupling * wind * imaginary_wave_curvature
    )
    imaginary_wave_forcing = (
        parameters.wave_damping_rate * imaginary_wave
        - parameters.wave_rotation_rate * real_wave
        - parameters.cooling_rate_gradient * imaginary_wave_slope
        - parameters.cooling_rate * imaginary_wave_curvature
        + parameters.wave_wind_coupling * real_wave * mean_flow_term
        - parameters.wave_wind_coupling * wind * real_wave_curvature
    )
    wind_forcing = (
        parameters.wind_relaxation_forcing
        - parameters.cooling_gradient_minus_rate * wind_slope
        - parameters.cooling_rate * wind_curvature
        + parameters.wave_flux_factor * (imaginary_wave * real_wave_curvature - real_wave * imaginary_wave_curvature)
    )
    return np.concatenate(
        [
            parameters.wave_operator_inverse @ real_wave_forcing,
            parameters.wave_operator_inverse @ imaginary_wave_forcing,
            parameters.wind_operator_inverse @ wind_forcing,
        ]
    )
