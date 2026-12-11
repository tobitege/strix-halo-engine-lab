#pragma once

#include "strix/serve/run.hpp"

namespace strix::glm::serve {

// The GLM serve entry (apps/glm_serve_main.cpp): strix-glm5-serve calls it with no scope; strix-serve calls it through
// the registered "glm5" row with the shell's scope.
int run_serve(int argc, char** argv, const strix::serve::ServiceFactory::ServeScoped* scoped);

void install_session_service(strix::serve::ServiceFactories&);

}  // namespace strix::glm::serve
