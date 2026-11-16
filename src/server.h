#ifndef INZ_SERVER_H
#define INZ_SERVER_H

#include "engine.h"

// effort: reasoning effort for chat requests that do not set one (NULL = the template's default)
int server_run(inz_engine *e, const char *host, int port, const char *api_key, const char *effort);

#endif
