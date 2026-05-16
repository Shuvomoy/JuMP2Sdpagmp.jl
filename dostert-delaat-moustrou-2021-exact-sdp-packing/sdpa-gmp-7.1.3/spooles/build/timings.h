#ifndef _TIMINGS_
#define _TIMINGS_
#include <sys/time.h>
static struct timeval  TV ;
#define MARKTIME(t) \
   gettimeofday(&TV, NULL) ; \
   t = (TV.tv_sec + 0.000001*TV.tv_usec)
#endif

