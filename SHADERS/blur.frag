#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(binding = 0) uniform sampler2D cubeTexture;
layout(location = 0) out vec4 outColor;

// Receive Time from C++
layout(push_constant) uniform PushConsts {
    float time;
} pushConsts;

void main() {
    vec4 original = texture(cubeTexture, fragTexCoord);
    
    // --- Animated Glow Logic ---
    
    // 1. Pulse: Make the blur size (glow width) breathe in and out
    // Base 4.0 + fluctuating 1.0
    float animatedStep = 4.0 + sin(pushConsts.time * 3.0) * 1.0; 
    
    vec2 texelSize = animatedStep / vec2(textureSize(cubeTexture, 0));
    vec4 blurSum = vec4(0.0);
    int boxSize = 5; 

    // 2. Wiggle: Create a "Heat Haze" distortion vector
    // We use Sine waves based on Y coordinate and Time
    vec2 distortion = vec2(
        sin(fragTexCoord.y * 50.0 + pushConsts.time * 10.0) * 0.001, // Horizontal Shake
        0.0 
    );

    for (int x = -boxSize; x <= boxSize; x++) {
        for (int y = -boxSize; y <= boxSize; y++) {
            // 3. Apply distortion to the neighbor lookup
            vec2 offset = vec2(float(x), float(y)) * texelSize;
            blurSum += texture(cubeTexture, fragTexCoord + offset + distortion);
        }
    }
    
    float totalSamples = float((boxSize * 2 + 1) * (boxSize * 2 + 1));
    vec4 blurredResult = blurSum / totalSamples;

    // 4. Fire Tint & Intensity
    // We multiply the blur by an orange/red color to enforce the fire look
    vec4 fireTint = vec4(1.3, 0.9, 0.7, 1.0); 
    
    // Pulse intensity
    float brightness = 1.5 + sin(pushConsts.time * 8.0) * 0.3; // Fast flicker

    outColor = original + (blurredResult * fireTint * brightness); 
}