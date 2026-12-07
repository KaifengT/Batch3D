in vec2 TexCoord;
out vec4 FragColor;
uniform sampler2D u_Texture;
uniform float u_Exposure;
uniform vec4 u_Background;

vec3 linearToSrgb(vec3 x) {
    return mix(12.92 * x, 1.055 * pow(max(x, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055,
               step(vec3(0.0031308), x));
}

void main() {
    // OptiX accumulates coverage-premultiplied linear radiance. Tone mapping
    // must take place on straight color, and coverage is never denoised.
    vec4 sampleColor = texture(u_Texture, TexCoord);
    float coverage = clamp(sampleColor.a, 0.0, 1.0);
    vec3 radiance = max(sampleColor.rgb / max(coverage, 1e-6), vec3(0.0)) * exp2(u_Exposure);
    vec3 mapped = clamp((radiance * (2.51 * radiance + 0.03)) /
                        (radiance * (2.43 * radiance + 0.59) + 0.14), 0.0, 1.0);
    vec3 foreground = linearToSrgb(mapped);
    vec3 color = foreground * coverage + u_Background.rgb * u_Background.a * (1.0 - coverage);
    float alpha = coverage + u_Background.a * (1.0 - coverage);
    FragColor = vec4(color, alpha);
}
