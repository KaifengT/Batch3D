#version 410 core
uniform mat4 vp;
uniform vec3 u, v, eye;
uniform vec2 firstCell, viewport;
uniform int columns, cellCount, coloredRow;
uniform float spacing, falloff, angleFade;
uniform bool lightGrid;
out vec4 tint;

void main() {
    bool alongV = gl_InstanceID < cellCount;
    int cell = gl_InstanceID % cellCount;
    vec2 index = firstCell + vec2(cell % columns, cell / columns);
    vec3 direction = alongV ? v : u;
    vec3 a = spacing * (u * index.x + v * index.y);
    vec3 b = a + spacing * direction;
    vec4 ca = vp * vec4(a, 1.0), cb = vp * vec4(b, 1.0);
    float da = ca.z + ca.w, db = cb.z + cb.w;
    if (da < 0.0 && db < 0.0) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    if (da < 0.0) ca = mix(ca, cb, da / (da - db));
    if (db < 0.0) cb = mix(ca, cb, da / (da - db));
    vec2 delta = (cb.xy / cb.w - ca.xy / ca.w) * viewport;
    vec2 perp = vec2(-delta.y, delta.x) / max(length(delta), 1e-8);
    bool positiveSide = (gl_VertexID & 1) == 0;
    gl_Position = gl_VertexID < 2 ? ca : cb;
    gl_Position.xy += (positiveSide ? 2.0 : -2.0) * perp * gl_Position.w / viewport;

    float dist = distance(eye, positiveSide ? a : b);
    float fade = angleFade * max(1.0 - dist * falloff, 0.0);
    if ((alongV ? int(index.x) : int(index.y)) == coloredRow) {
        vec3 rgb = direction.x * vec3(0.69, 0.18, 0.32)
                 + direction.y * vec3(0.53, 0.76, 0.45)
                 + direction.z * vec3(0.01, 0.30, 0.67);
        tint = vec4(rgb, 0.9) * fade;
    } else if (lightGrid) {
        // On a pale surface, let distant lines vanish without darkening their RGB.
        tint = vec4(0.75, 0.75, 0.75, 0.8 * fade);
    } else {
        tint = vec4(0.35, 0.35, 0.35, 0.8) * fade;
    }
}
