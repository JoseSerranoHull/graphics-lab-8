#version 450

layout(location = 0) in vec2 fragTexCoord;

// This binding points to 'sceneImage' (The output of Pass 2: The Cube on black bg)
layout(binding = 0) uniform sampler2D cubeTexture; 

layout(location = 0) out vec4 outColor;

void main() {
    // 1. Sample the Original (Sharp) Image
    vec4 original = texture(cubeTexture, fragTexCoord);
    
    // 2. Calculate the Blurred Image (Box Blur)
    // ---------------------------------------------------------
    
    // stepSize: How far apart to sample. 
    // Higher value (e.g., 3.0 or 4.0) makes the glow wider/larger.
    float stepSize = 4.0; 
    
    // Calculate the size of a single pixel in UV space
    vec2 texelSize = stepSize / vec2(textureSize(cubeTexture, 0));
    
    vec4 blurSum = vec4(0.0);
    
    // boxSize: The radius of the blur grid. 
    // 5 means we sample from -5 to +5 (an 11x11 grid).
    int boxSize = 5; 

    for (int x = -boxSize; x <= boxSize; x++) {
        for (int y = -boxSize; y <= boxSize; y++) {
            // Calculate offset for the neighbor pixel
            vec2 offset = vec2(float(x), float(y)) * texelSize;
            
            // Add neighbor color to our sum
            blurSum += texture(cubeTexture, fragTexCoord + offset);
        }
    }
    
    // Average the result: Divide sum by total number of samples
    // Grid width is (boxSize * 2 + 1)
    float totalSamples = float((boxSize * 2 + 1) * (boxSize * 2 + 1));
    vec4 blurredResult = blurSum / totalSamples;
    // ---------------------------------------------------------

    // 3. Combine (Additive Blending) [cite: 317]
    // Final = Original + (Blur * Intensity)
    // 1.5 is the glow intensity. Increase it to make the fire look "hotter".
    outColor = original + (blurredResult * 1.5); 
}