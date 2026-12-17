from jax.lax import rsqrt


def one_over_h_of_z(z, params):
    return (
        1
        / params.h
        * rsqrt(
            params.omr * (1 + z) ** 4
            + params.omm * (1 + z) ** 3
            + (1 - params.omr - params.omm)
        )
    )
