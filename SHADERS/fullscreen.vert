#version 450

layout(location = 0) out vec2 fragTexCoord;

void main() {
    // Generates a full-screen triangle that covers the screen [-1, 1]
    // This effectively creates a 2D canvas for our post-processing
    const vec2 pos[3] = vec2[3](
        vec2(-1.0f, -1.0f),
        vec2(3.0f, -1.0f),
        vec2(-1.0f, 3.0f)
    );

    gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
    fragTexCoord = 0.5 * pos[gl_VertexIndex] + 0.5;
}