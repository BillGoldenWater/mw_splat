/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

fn loss(value: vec4f, reference: vec4f) -> f32 {
    let black = value.rgb - reference.rgb;
    let white = black + vec3f(reference.a - value.a);
    return (dot(black, black) + dot(white, white)) / 6.0;
}

fn loss_grad(value: vec4f, reference: vec4f, norm: f32) -> vec4f {
    let black = value.rgb - reference.rgb;
    let white = black + vec3f(reference.a - value.a);
    return vec4f(
            (black + white) * (2.0 * norm / 6.0),
            -2.0 * norm / 6.0 * (white.x + white.y + white.z),
        );
}
