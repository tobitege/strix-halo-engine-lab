#include "glm/serve/serve_entry.hpp"

// Thin wrapper: strix-glm5-serve runs the shared GLM serve entry with its own listener defaults.
int main(int argc, char** argv) { return strix::glm::serve::run_serve(argc, argv, nullptr); }
