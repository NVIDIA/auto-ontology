// SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
// All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { NodeProgram } from 'sigma/rendering';
import type { InstancedProgramDefinition, ProgramInfo } from 'sigma/rendering';
import type { NodeDisplayData, RenderParams } from 'sigma/types';
import { floatColor } from 'sigma/utils';

/** Corner radius as a fraction of the square's half-side. */
export const SQUARE_CORNER_RATIO = 0.3;

const { UNSIGNED_BYTE, FLOAT } = WebGLRenderingContext;

const DEVICE_PIXEL_RATIO = typeof window === 'undefined' ? 1 : Math.max(1, window.devicePixelRatio);
// Same layers as the circle program: a 1 CSS px outline, a 2 CSS px band, then the fill.
const OUTLINE_PX = DEVICE_PIXEL_RATIO;
const BAND_PX = Math.max(2, DEVICE_PIXEL_RATIO * 2);

const VERTEX_SHADER = /* glsl */ `
attribute vec2 a_position;
attribute float a_size;
attribute float a_angle;
attribute vec4 a_outlineColor;
attribute vec4 a_bandColor;
attribute vec4 a_fillColor;

uniform mat3 u_matrix;
uniform float u_sizeRatio;
uniform float u_correctionRatio;

varying vec2 v_diffVector;
varying float v_radius;
varying vec4 v_outlineColor;
varying vec4 v_bandColor;
varying vec4 v_fillColor;

#ifdef PICKING_MODE
attribute vec4 a_id;
varying vec4 v_color;
#endif

void main() {
  float size = a_size * u_correctionRatio / u_sizeRatio * 4.0;
  vec2 diffVector = size * vec2(cos(a_angle), sin(a_angle));
  vec2 position = a_position + diffVector;
  gl_Position = vec4((u_matrix * vec3(position, 1)).xy, 0, 1);

  v_radius = size / 2.0;
  v_diffVector = diffVector;
  v_outlineColor = a_outlineColor;
  v_bandColor = a_bandColor;
  v_fillColor = a_fillColor;
  #ifdef PICKING_MODE
  v_color = a_id;
  #endif
}
`;

// `v_radius` is the circle that the node's triangle covers; the square is drawn inside
// it, and `processVisibleItem` grows `a_size` by sqrt(2) so the square's half-side
// equals the node's own `size`.
const FRAGMENT_SHADER = /* glsl */ `
precision highp float;

varying vec2 v_diffVector;
varying float v_radius;
varying vec4 v_outlineColor;
varying vec4 v_bandColor;
varying vec4 v_fillColor;

#ifdef PICKING_MODE
varying vec4 v_color;
#endif

uniform float u_correctionRatio;

const float bias = 255.0 / 254.0;

void main(void) {
  float halfSide = v_radius * 0.70710678;
  float corner = halfSide * ${SQUARE_CORNER_RATIO.toFixed(3)};
  vec2 q = abs(v_diffVector) - vec2(halfSide - corner);
  // Signed distance to the rounded square: negative inside.
  float d = length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - corner;

  float aa = 1.5 * u_correctionRatio;
  float outline = ${OUTLINE_PX.toFixed(2)} * u_correctionRatio;
  float band = ${BAND_PX.toFixed(2)} * u_correctionRatio;

  #ifdef PICKING_MODE
  if (d > 0.0) gl_FragColor = vec4(0.0);
  else {
    gl_FragColor = v_color;
    gl_FragColor.a *= bias;
  }
  #else
  vec4 color = v_fillColor;
  color = mix(color, v_bandColor, smoothstep(-(outline + band) - aa, -(outline + band), d));
  color = mix(color, v_outlineColor, smoothstep(-outline - aa, -outline, d));
  color.a *= bias * (1.0 - smoothstep(-aa, 0.0, d));
  // Sigma blends with premultiplied alpha, so the transparent area around the square
  // (the rest of the covering triangle) must output zero rgb, not the fill colour.
  gl_FragColor = vec4(color.rgb * color.a, color.a);
  #endif
}
`;

const UNIFORMS = ['u_sizeRatio', 'u_correctionRatio', 'u_matrix'] as const;
type Uniform = (typeof UNIFORMS)[number];

type SquareNodeData = NodeDisplayData & { borderColor?: string; bandColor?: string };

const ANGLE_1 = 0;
const ANGLE_2 = (2 * Math.PI) / 3;
const ANGLE_3 = (4 * Math.PI) / 3;

/**
 * Rounded-square node with the same outline, band and fill layers as the circle
 * `NodeCircleBorderProgram`: Figma's Table, View and Materialized View nodes.
 * Reads `borderColor` (outline), `bandColor` and `color` (fill) off the node.
 */
export class NodeSquareProgram extends NodeProgram<Uniform> {
	getDefinition(): InstancedProgramDefinition<Uniform> {
		return {
			VERTICES: 3,
			VERTEX_SHADER_SOURCE: VERTEX_SHADER,
			FRAGMENT_SHADER_SOURCE: FRAGMENT_SHADER,
			METHOD: WebGLRenderingContext.TRIANGLES,
			UNIFORMS: [...UNIFORMS],
			ATTRIBUTES: [
				{ name: 'a_position', size: 2, type: FLOAT },
				{ name: 'a_id', size: 4, type: UNSIGNED_BYTE, normalized: true },
				{ name: 'a_size', size: 1, type: FLOAT },
				{ name: 'a_outlineColor', size: 4, type: UNSIGNED_BYTE, normalized: true },
				{ name: 'a_bandColor', size: 4, type: UNSIGNED_BYTE, normalized: true },
				{ name: 'a_fillColor', size: 4, type: UNSIGNED_BYTE, normalized: true },
			],
			CONSTANT_ATTRIBUTES: [{ name: 'a_angle', size: 1, type: FLOAT }],
			CONSTANT_DATA: [[ANGLE_1], [ANGLE_2], [ANGLE_3]],
		};
	}

	processVisibleItem(nodeIndex: number, startIndex: number, data: SquareNodeData): void {
		const array = this.array;
		let i = startIndex;
		array[i++] = data.x;
		array[i++] = data.y;
		array[i++] = nodeIndex;
		array[i++] = data.size * Math.SQRT2;
		array[i++] = floatColor(data.borderColor ?? '#000000');
		array[i++] = floatColor(data.bandColor ?? '#ffffff');
		array[i++] = floatColor(data.color);
	}

	setUniforms(params: RenderParams, { gl, uniformLocations }: ProgramInfo<Uniform>): void {
		gl.uniform1f(uniformLocations.u_correctionRatio, params.correctionRatio);
		gl.uniform1f(uniformLocations.u_sizeRatio, params.sizeRatio);
		gl.uniformMatrix3fv(uniformLocations.u_matrix, false, params.matrix);
	}
}
