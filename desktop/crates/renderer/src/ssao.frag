#version 410 core
out vec4 ambient;
uniform sampler2D surfaces;
uniform mat4 projection;
uniform int kernelSize;
uniform float magnitude;

// One repeatable realization of GLWidget.generateNoiseTexture(4, 4) followed by
// GLWidget.generateSSAOKernel(64), with NumPy seed 0. Each kernel vector already
// includes the legacy quadratic radius scale, 0.1 + 0.9 * (i / 64)^2.
const vec2 rotations[16] = vec2[](
    vec2(0.0976270065, 0.430378735),
    vec2(0.0897663683, -0.152690396),
    vec2(-0.124825574, 0.783546031),
    vec2(-0.233116969, 0.583450079),
    vec2(0.136089116, 0.851193249),
    vec2(-0.825741410, -0.959563196),
    vec2(0.556313515, 0.740024269),
    vec2(0.598317146, -0.0770412758),
    vec2(-0.763451159, 0.279842049),
    vec2(0.889337838, 0.0436966419),
    vec2(-0.470888764, 0.548467398),
    vec2(0.136867896, -0.962420404),
    vec2(0.224191442, 0.233867988),
    vec2(0.363640606, -0.280984193),
    vec2(0.395262390, -0.879549086),
    vec2(0.341275752, -0.579234898)
);
const vec3 kernel[64] = vec3[](
    vec3(-0.0642758161, -0.0474617891, 0.0601331778),
    vec3(0.0148633327, -0.0130004017, 0.0982550979),
    vec3(0.0682596862, -0.0556219257, 0.0492277630),
    vec3(-0.0664314106, -0.0772857741, 0.00363266259),
    vec3(0.0525138192, -0.0846172124, 0.0282437913),
    vec3(-0.00880248845, -0.0667777508, 0.0811914802),
    vec3(-0.0620797463, -0.0709256753, 0.0525381379),
    vec3(0.0420597531, -0.0973452106, 0.0320019834),
    vec3(-0.0604767539, -0.0261655040, 0.0931030735),
    vec3(0.0630553365, -0.0791447014, 0.0603031851),
    vec3(0.0697674453, -0.0833839625, 0.0552896820),
    vec3(0.107464015, -0.00707062799, 0.0665262118),
    vec3(0.102961384, 0.0226424504, 0.0788386166),
    vec3(0.0605208129, -0.116560698, 0.0394526534),
    vec3(-0.0646417663, -0.113038458, 0.0592599921),
    vec3(-0.0684749335, -0.128066421, 0.0352424495),
    vec3(-0.128285915, -0.0604276583, 0.0656146482),
    vec3(-0.106234811, 0.0469132029, 0.115090795),
    vec3(0.0257396884, -0.0906707123, 0.142908320),
    vec3(0.00877779163, -0.153316304, 0.0925915167),
    vec3(0.0316718109, 0.179028511, 0.0474191271),
    vec3(-0.128640831, 0.118699692, 0.0901737288),
    vec3(-0.177504256, 0.104287826, 0.0139874564),
    vec3(-0.103953339, -0.156383052, 0.107218340),
    vec3(0.0382866748, -0.212378487, 0.0689933077),
    vec3(0.113301180, -0.170604303, 0.119925417),
    vec3(0.127475679, -0.164879993, 0.135404080),
    vec3(0.116268560, 0.228483677, 0.0443936884),
    vec3(-0.260271192, 0.0788927600, 0.0127825718),
    vec3(0.215301543, 0.169009343, 0.0786540955),
    vec3(-0.130852401, 0.213937744, 0.160516918),
    vec3(-0.0394125618, 0.258211851, 0.169092044),
    vec3(0.165849850, -0.168413728, 0.223059714),
    vec3(0.191161603, -0.0630473644, 0.273120314),
    vec3(0.214108899, 0.0456601940, 0.278192878),
    vec3(0.319496274, 0.161140755, 0.0907667801),
    vec3(0.216230154, 0.00127132447, 0.318256974),
    vec3(0.368502170, 0.116339847, 0.106378376),
    vec3(-0.242105544, 0.338280916, 0.0328302905),
    vec3(-0.324332267, -0.133849367, 0.255785316),
    vec3(0.234262928, -0.307023466, 0.234021664),
    vec3(0.234570488, -0.141581163, 0.381091326),
    vec3(-0.348514736, -0.192857563, 0.281238109),
    vec3(0.0821727514, 0.106728718, 0.488027066),
    vec3(0.109190449, 0.225065738, 0.462015331),
    vec3(0.177437901, -0.0800046474, 0.509000540),
    vec3(0.509286702, -0.170090914, 0.175655693),
    vec3(-0.0666874498, 0.407520682, 0.414903283),
    vec3(0.489279330, 0.325801522, 0.148317471),
    vec3(-0.334440202, 0.350928664, 0.398540795),
    vec3(0.216487646, 0.504077494, 0.347348362),
    vec3(-0.453012794, 0.475723922, 0.139248699),
    vec3(-0.395074964, 0.135270312, 0.554480791),
    vec3(-0.428655714, 0.396554053, 0.416403711),
    vec3(0.670273900, 0.150711238, 0.276928037),
    vec3(-0.156524494, -0.726549387, 0.179862827),
    vec3(0.473444432, -0.111407049, 0.621336043),
    vec3(0.421660274, 0.695721567, 0.0243654028),
    vec3(0.661875248, 0.495240301, 0.144388124),
    vec3(-0.767039597, -0.219957933, 0.333565384),
    vec3(0.463205606, -0.661344409, 0.376792938),
    vec3(0.0383934006, -0.813366950, 0.423030168),
    vec3(-0.485233963, -0.778756261, 0.224522233),
    vec3(0.572661519, -0.538300753, 0.572065771)
);

// View-space normal and Z are stored together. Recover XY at this texel's center.
// This also handles orthographic, off-center and skewed calibration matrices.
vec3 positionAt(ivec2 pixel, float z, ivec2 size) {
    vec2 ndc = (vec2(pixel) + 0.5) * (2.0 / vec2(size)) - 1.0;
    float clipW = projection[2][3] * z + projection[3][3];
    vec2 xy = inverse(mat2(projection)) * (ndc * clipW - projection[2].xy * z - projection[3].xy);
    return vec3(xy, z);
}

void main() {
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    ivec2 size = textureSize(surfaces, 0);
    vec4 center = texelFetch(surfaces, pixel, 0);
    ambient = vec4(1.0);
    if (center.w >= 0.0 || dot(center.xyz, center.xyz) < 1e-12) return;

    vec3 position = positionAt(pixel, center.w, size);
    vec3 normal = normalize(center.xyz);
    vec3 noise = vec3(rotations[(pixel.y % 4) * 4 + pixel.x % 4], 0.0);
    vec3 tangent = noise - normal * dot(noise, normal);
    if (dot(tangent, tangent) < 1e-10) {
        // Noise is in XY. It can be parallel to an edge-on mesh normal.
        tangent = cross(normal, vec3(0.0, 0.0, 1.0));
    }
    tangent = normalize(tangent);
    mat3 basis = mat3(tangent, normalize(cross(normal, tangent)), normal);

    // GLWidget's default AO magnitude is 60. clipW is -viewZ for perspective
    // and 1 for orthographic, as selected by u_projMode in the original shader.
    float clipW = projection[2][3] * position.z + projection[3][3];
    float radius = magnitude * 5.0 * clipW / (float(size.y) * projection[1][1]);
    const float depthBias = 0.05;
    float blocked = 0.0;
    for (int i = 0; i < kernelSize; ++i) {
        int j = i % kernel.length();
        vec3 sampleVector = kernel[j];
        if (kernelSize != kernel.length()) {
            float original = float(j) / float(kernel.length());
            float fraction = float(i) / float(kernelSize);
            sampleVector *= (0.1 + 0.9 * fraction * fraction) / (0.1 + 0.9 * original * original);
            if (i >= kernel.length()) sampleVector.xy = vec2(-sampleVector.y, sampleVector.x);
        }
        vec3 probe = position + basis * (sampleVector * radius);
        vec4 clip = projection * vec4(probe, 1.0);
        if (clip.w <= 0.0) continue;
        vec2 uv = 0.5 * (clip.xy / clip.w) + 0.5;
        // Match the reference position map, including CLAMP_TO_EDGE and its
        // zero clear value. The depth-range weight controls silhouette falloff.
        float depth = texture(surfaces, uv).w;
        if (depth < probe.z + depthBias) continue;
        float dz = abs(position.z - depth);
        blocked += smoothstep(0.0, 1.0, radius / max(dz, 1e-12) + 1e-4);
    }
    ambient = vec4(1.0 - blocked / (6.0 * float(kernelSize)));
}
