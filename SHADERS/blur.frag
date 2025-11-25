#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(binding = 0) uniform sampler2D sceneTexture; // Points to the scene image (Pass 2 output)

layout(location = 0) out vec4 outColor;

void main() {
    // 1. Sample the Original (Sharp) Image
    vec4 originalColor = texture(sceneTexture, fragTexCoord);

    // 2. Calculate the Blurred Image (Box Blur)
    // We use a larger stepSize to make the glow spread further outwards
    float stepSize = 4.0; 
    vec2 texelSize = stepSize / vec2(textureSize(sceneTexture, 0));
    
    vec4 blurredColor = vec4(0.0);
    int boxSize = 5; // 5x5 neighborhood (Radius 5)

    for (int x = -boxSize; x <= boxSize; x++) {
        for (int y = -boxSize; y <= boxSize; y++) {
            vec2 offset = vec2(float(x), float(y)) * texelSize;
            blurredColor += texture(sceneTexture, fragTexCoord + offset);
        }
    }

    // Average the samples
    int totalSamples = (boxSize * 2 + 1) * (boxSize * 2 + 1);
    blurredColor = blurredColor / float(totalSamples);

    // 3. Additive Blending (The Glow)
    // Formula: Final = Original + (Blur * Intensity)
    // We multiply by 1.5 to make the glow brighter and "hotter"
    // If you want a specific colored glow (like blue), you could multiply by vec4(0.5, 0.5, 1.0, 1.0)
    
    outColor = (originalColor + (blurredColor * 1.5)) * vec4(0.0, 0.25, 1.0, 1.0);
}