#version 450

layout(location = 0) in vec2 fragTexCoord;
layout(binding = 0) uniform sampler2D cubeTexture;
layout(location = 0) out vec4 outColor;

layout(push_constant) uniform PushConsts {
    float time;
} pushConsts;

// Simple pseudo-random noise function
float rand(vec2 co){
    return fract(sin(dot(co.xy ,vec2(12.9898,78.233))) * 43758.5453);
}

// 2D Noise function for smoother distortion
float noise(vec2 st) {
    vec2 i = floor(st);
    vec2 f = fract(st);
    float a = rand(i);
    float b = rand(i + vec2(1.0, 0.0));
    float c = rand(i + vec2(0.0, 1.0));
    float d = rand(i + vec2(1.0, 1.0));
    vec2 u = f*f*(3.0-2.0*f);
    return mix(a, b, u.x) + (c - a)* u.y * (1.0 - u.x) + (d - b) * u.x * u.y;
}

void main() {
    vec4 original = texture(cubeTexture, fragTexCoord);
    
    // --- 1. Chaos/Noise Distortion ---
    // Instead of simple sine waves, we use noise to break the square edges
    // This makes the blur look like "flames" rather than a "smudge"
    float noiseVal = noise(fragTexCoord * 10.0 + vec2(0.0, pushConsts.time * 2.0));
    vec2 distortion = vec2(
        (noiseVal - 0.5) * 0.02, // Wiggle X
        (noiseVal - 0.5) * 0.03  // Wiggle Y (Vertical flames)
    );

    // --- 2. Blur Logic ---
    float stepSize = 3.0 + sin(pushConsts.time * 5.0) * 0.5; // Pulsing size
    vec2 texelSize = stepSize / vec2(textureSize(cubeTexture, 0));
    vec4 blurSum = vec4(0.0);
    int boxSize = 6; 

    // Weighted Blur Loop
    for (int x = -boxSize; x <= boxSize; x++) {
        for (int y = -boxSize; y <= boxSize; y++) {
            vec2 offset = vec2(float(x), float(y)) * texelSize;
            
            // Add distortion to the offset to "scatter" the light
            blurSum += texture(cubeTexture, fragTexCoord + offset + distortion);
        }
    }
    
    float totalSamples = float((boxSize * 2 + 1) * (boxSize * 2 + 1));
    vec4 blurredResult = blurSum / totalSamples;

    // --- 3. Fire Color Gradient (Vertical) ---
    // Bottom (y=1.0 in UV usually, depending on coord system): Yellow/White
    // Top (y=0.0): Red/Orange
    // Adjust mix factor based on Y coordinate
    vec3 hotColor = vec3(1.5, 1.2, 0.1); // Bright Yellow
    vec3 coldColor = vec3(1.0, 0.1, 0.0); // Deep Red
    
    // We mix based on Y. 
    // Assuming UV (0,0) is top-left, so Y=0 is top (Red), Y=1 is bottom (Yellow)
    vec3 fireTint = mix(coldColor, hotColor, fragTexCoord.y);

    // --- 4. Intensity Pulse ---
    float pulse = 1.2 + noise(vec2(pushConsts.time * 10.0, 0.0)) * 0.5; // Fast flicker

    // Combine
    // We multiply the blurred result by our gradient and pulse
    vec4 glowEffect = blurredResult * vec4(fireTint, 1.0) * pulse;

    // Additive Blend
    outColor = original + glowEffect;
}