#pragma once

#include "strix/serve/run.hpp"

namespace strix::deepseek41 {
// The DeepSeek V4.1 serve entry: argv[0] first, as the binary receives it. With a scope (strix-serve) the HTTP owner is
// handed to the shared serve shell; with nullptr it serves through the shared lifecycle with this family's own defaults.
int run_serve(int argc, char** argv, const strix::serve::ServiceFactory::ServeScoped* scoped);
// Registers the "deepseek41" row of the serve shell.
void install_session_service(strix::serve::ServiceFactories& factories);
}  // namespace strix::deepseek41
