#version 450
layout(location = 1) in vec2 fragTexCoord;
layout(binding = 1) uniform sampler2D sceneTexture; // Points to offscreenImage
layout(location = 0) out vec4 outColor;
void main() {
    outColor = texture(sceneTexture, fragTexCoord);
}