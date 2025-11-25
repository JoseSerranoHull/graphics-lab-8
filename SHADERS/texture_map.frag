#version 450

layout(location = 1) in vec2 fragTexCoord;

// Points to the offscreen image (skybox + fire)
layout(binding = 1) uniform sampler2D sceneTexture;

layout(location = 0) out vec4 outColor;

void main() {
    // 1. Sample Original (Sharp) Scene
    vec4 originalColor = texture(sceneTexture, fragTexCoord);

    // 2. Calculate Blur (The "Glow" Source)
    // We use a large step size to make the glow spread out
    float stepSize = 4.0; 
    vec2 texelSize = stepSize / vec2(textureSize(sceneTexture, 0));
    
    vec4 blurredColor = vec4(0.0);
    int boxSize = 5; // 5x5 neighborhood

    for (int x = -boxSize; x <= boxSize; x++) {
        for (int y = -boxSize; y <= boxSize; y++) {
            vec2 offset = vec2(float(x), float(y)) * texelSize;
            blurredColor += texture(sceneTexture, fragTexCoord + offset);
        }
    }

    // Average the samples
    int totalSamples = (boxSize * 2 + 1) * (boxSize * 2 + 1);
    blurredColor = blurredColor / float(totalSamples);

    // 3. Additive Blending (The "Bloom" Logic)
    // Formula: Final = Original + (Blur * Intensity)
    // We multiply the blur by 1.5 to make the glow really bright ("hot")
    vec4 glow = blurredColor * 1.5;
    
    outColor = originalColor + glow;
}