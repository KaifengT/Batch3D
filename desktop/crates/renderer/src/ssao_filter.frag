#version 410 core
out vec4 ambient;
uniform sampler2D surfaces, rawAO;

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(surfaces, 0);
    vec4 center = texelFetch(surfaces, pixel, 0);
    ambient = vec4(1.0);
    if (center.w >= 0.0 || dot(center.xyz, center.xyz) < 1e-12) return;
    vec3 normal = normalize(center.xyz);

    // Original 5x5 bilateral kernel: spatial sigma 2 px, depth sigma 0.5
    // view units, and normal falloff exp(-32 * (1 - dot(N, Ns))^2).
    const float spatialSigma = 2.0;
    const float depthSigma = 0.5;
    const float normalFalloff = 32.0;
    float sum = 0.0;
    float weights = 0.0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            ivec2 q = clamp(pixel + ivec2(x, y), ivec2(0), size - 1);
            vec4 neighbor = texelFetch(surfaces, q, 0);
            if (neighbor.w >= 0.0 || dot(neighbor.xyz, neighbor.xyz) < 1e-12) continue;
            float dz = neighbor.w - center.w;
            float dn = 1.0 - max(dot(normal, normalize(neighbor.xyz)), 0.0);
            float weight = exp(-float(x*x + y*y) / (2.0 * spatialSigma * spatialSigma)
                               -dz*dz / (2.0 * depthSigma * depthSigma) - normalFalloff * dn*dn);
            sum += weight * texelFetch(rawAO, q, 0).r;
            weights += weight;
        }
    }
    ambient = vec4(weights > 0.0 ? clamp(sum / weights, 0.0, 1.0) : texelFetch(rawAO, pixel, 0).r);
}
