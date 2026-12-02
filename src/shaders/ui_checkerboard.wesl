/*
 * SPDX-FileCopyrightText: 2026 Golden_Water
 *
 * SPDX-License-Identifier: MPL-2.0
 */

struct ImmCheckerboard {
    canvas_dims: vec2f,
}
var<immediate> imm: ImmCheckerboard;

struct Out {
    @builtin(position) pos: vec4f,
    @location(0) pos_screen: vec2f,
}

const vertices = array<vec2f, 6>(
        vec2f(-1.0, -1.0),
        vec2f(1.0, -1.0),
        vec2f(1.0, 1.0),
        vec2f(-1.0, -1.0),
        vec2f(1.0, 1.0),
        vec2f(-1.0, 1.0),
    );

@vertex
fn vs_main(@builtin(vertex_index) v_i: u32) -> Out {
    let vertex = vertices[v_i];

    var out: Out;
    out.pos = vec4f(vertex, 0.0, 1.0);
    out.pos_screen = (vertex * 0.5 + 0.5) * imm.canvas_dims;
    return out;
}

const CELL_SIZE = 32.;
const BRIGHT = vec3f(0.8);
const DARK = vec3f(0.6);

@fragment
fn fs_main(in: Out) -> @location(0) vec4f {
    let cell = vec2u(floor(in.pos_screen / CELL_SIZE));
    let rgb = select(BRIGHT, DARK, (cell.x + cell.y) % 2 == 0);
    return vec4f(rgb, 1.0);
}
