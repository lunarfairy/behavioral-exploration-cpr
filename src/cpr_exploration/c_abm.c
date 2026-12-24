/* High-performance exact asynchronous Monte Carlo kernels for the
 * coupled eco-evolutionary common-pool resource model with autonomous exploration.
 *
 * Implements:
 *   1. Exact well-mixed birth-death MFPT / collapse-probability sweeps (multi-threaded)
 *   2. Exact well-mixed stochastic basin survival S_N(eps, T) over uniform ICs
 *   3. Exact structured-population ABM on arbitrary CSR graphs (ER random graphs
 *      and 2D periodic square lattices) for trajectories and stochastic survival
 *
 * Compile on macOS/Linux:
 *   clang -O3 -shared -fPIC -pthread -o libcpr_abm.so c_abm.c -lm
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ---------------- SplitMix64 + xoshiro256** PRNG ---------------- */

typedef struct {
    uint64_t s[4];
} rng_t;

static inline uint64_t splitmix64(uint64_t *x) {
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void rng_seed(rng_t *r, uint64_t seed) {
    uint64_t x = seed;
    for (int i = 0; i < 4; ++i) {
        r->s[i] = splitmix64(&x);
    }
}

static inline uint64_t rotl64(const uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

static inline uint64_t rng_u64(rng_t *r) {
    const uint64_t result = rotl64(r->s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = r->s[1] << 17;
    r->s[2] ^= r->s[0];
    r->s[3] ^= r->s[1];
    r->s[1] ^= r->s[2];
    r->s[0] ^= r->s[3];
    r->s[2] ^= t;
    r->s[3] = rotl64(r->s[3], 45);
    return result;
}

static inline double rng_uniform(rng_t *r) {
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static inline double clip01(double v) {
    if (v < 0.0) return 0.0;
    if (v > 1.0) return 1.0;
    return v;
}

/* ---------------- Kernel 1: Well-mixed MFPT & collapse probability ---------------- */

typedef struct {
    double T;
    double eC;
    double eD;
    double eps;
    double p_bias;
    int N;
    double R0;
    int Nc0;
    double t_max;
    double r_thresh;
    int run_start;
    int run_end;
    uint64_t base_seed;
    double *out_taus;
    int32_t *out_collapsed;
    double *out_r_end;
    double *out_x_end;
} wm_mfpt_job_t;

static void *wm_mfpt_worker(void *arg) {
    wm_mfpt_job_t *job = (wm_mfpt_job_t *)arg;
    const double T = job->T;
    const double eC = job->eC;
    const double eD = job->eD;
    const double delta = eD - eC;
    const double eps = job->eps;
    const double one_m_eps = 1.0 - eps;
    const double eps_p = eps * job->p_bias;
    const double eps_q = eps * (1.0 - job->p_bias);
    const int N = job->N;
    const double invN = 1.0 / (double)N;
    const double invNm1 = 1.0 / (double)(N - 1);
    const double dt = invN;
    const double r_thresh = job->r_thresh;
    const int64_t max_steps = (int64_t)llround(job->t_max * (double)N);

    for (int run = job->run_start; run < job->run_end; ++run) {
        rng_t rng;
        rng_seed(&rng, job->base_seed + (uint64_t)run * 0x9e3779b97f4a7c15ULL + 17ULL);
        double R = job->R0;
        int Nc = job->Nc0;
        double tau = job->t_max;
        int32_t collapsed = 0;

        for (int64_t step = 1; step <= max_steps; ++step) {
            const double x = (double)Nc * invN;
            const double omx = 1.0 - x;
            const double p_dc = 0.5 + 0.5 * R * (1.0 - 2.0 * R);
            const double p_cd = 1.0 - p_dc;
            const double pair = one_m_eps * x * (double)(N - Nc) * invNm1;
            const double tp = pair * p_dc + eps_p * omx;
            const double tm = pair * p_cd + eps_q * x;

            const double u = rng_uniform(&rng);
            if (u < tp) {
                Nc += 1;
            } else if (u < tp + tm) {
                Nc -= 1;
            }
            const double x_new = (double)Nc * invN;
            R = clip01(R + dt * T * R * (1.0 - R - (eD - delta * x_new)));
            if (R <= r_thresh) {
                tau = (double)step * dt;
                collapsed = 1;
                break;
            }
        }
        job->out_taus[run] = tau;
        job->out_collapsed[run] = collapsed;
        job->out_r_end[run] = R;
        job->out_x_end[run] = (double)Nc * invN;
    }
    return NULL;
}

void wellmixed_mfpt(
    double T, double eC, double eD, double eps, double p_bias,
    int N, double R0, int Nc0, double t_max, double r_thresh,
    int n_runs, uint64_t base_seed, int n_threads,
    double *out_taus, int32_t *out_collapsed, double *out_r_end, double *out_x_end
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_runs) n_threads = n_runs;
    pthread_t *threads = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    wm_mfpt_job_t *jobs = (wm_mfpt_job_t *)malloc((size_t)n_threads * sizeof(wm_mfpt_job_t));

    int chunk = (n_runs + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        if (s >= n_runs) break;
        int e = s + chunk;
        if (e > n_runs) e = n_runs;
        jobs[t].T = T;
        jobs[t].eC = eC;
        jobs[t].eD = eD;
        jobs[t].eps = eps;
        jobs[t].p_bias = p_bias;
        jobs[t].N = N;
        jobs[t].R0 = R0;
        jobs[t].Nc0 = Nc0;
        jobs[t].t_max = t_max;
        jobs[t].r_thresh = r_thresh;
        jobs[t].run_start = s;
        jobs[t].run_end = e;
        jobs[t].base_seed = base_seed;
        jobs[t].out_taus = out_taus;
        jobs[t].out_collapsed = out_collapsed;
        jobs[t].out_r_end = out_r_end;
        jobs[t].out_x_end = out_x_end;
        pthread_create(&threads[t], NULL, wm_mfpt_worker, &jobs[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
    free(jobs);
}


/* ---------------- Kernel 2: Well-mixed stochastic basin survival over shared ICs ---------------- */

typedef struct {
    double T;
    double eC;
    double eD;
    double eps;
    double p_bias;
    int N;
    double t_hor;
    double r_persist;
    const double *init_R;
    const double *init_x;
    int start_idx;
    int end_idx;
    uint64_t base_seed;
    int32_t *out_survived;
    double *out_r_end;
    double *out_x_end;
} wm_surv_job_t;

static void *wm_surv_worker(void *arg) {
    wm_surv_job_t *job = (wm_surv_job_t *)arg;
    const double T = job->T;
    const double eC = job->eC;
    const double eD = job->eD;
    const double delta = eD - eC;
    const double eps = job->eps;
    const double one_m_eps = 1.0 - eps;
    const double eps_p = eps * job->p_bias;
    const double eps_q = eps * (1.0 - job->p_bias);
    const int N = job->N;
    const double invN = 1.0 / (double)N;
    const double invNm1 = 1.0 / (double)(N - 1);
    const double dt = invN;
    const int64_t max_steps = (int64_t)llround(job->t_hor * (double)N);

    for (int i = job->start_idx; i < job->end_idx; ++i) {
        rng_t rng;
        rng_seed(&rng, job->base_seed + (uint64_t)i * 0x9e3779b97f4a7c15ULL + 31ULL);
        double R = job->init_R[i];
        int Nc = (int)llround(job->init_x[i] * (double)N);
        if (Nc < 0) Nc = 0;
        if (Nc > N) Nc = N;

        for (int64_t step = 1; step <= max_steps; ++step) {
            const double x = (double)Nc * invN;
            const double omx = 1.0 - x;
            const double p_dc = 0.5 + 0.5 * R * (1.0 - 2.0 * R);
            const double p_cd = 1.0 - p_dc;
            const double pair = one_m_eps * x * (double)(N - Nc) * invNm1;
            const double tp = pair * p_dc + eps_p * omx;
            const double tm = pair * p_cd + eps_q * x;

            const double u = rng_uniform(&rng);
            if (u < tp) {
                Nc += 1;
            } else if (u < tp + tm) {
                Nc -= 1;
            }
            const double x_new = (double)Nc * invN;
            R = clip01(R + dt * T * R * (1.0 - R - (eD - delta * x_new)));
            if (R <= 1e-12) {
                R = 0.0;
                break;
            }
        }
        job->out_survived[i] = (R > job->r_persist) ? 1 : 0;
        job->out_r_end[i] = R;
        job->out_x_end[i] = (double)Nc * invN;
    }
    return NULL;
}

void wellmixed_survival_ensemble(
    double T, double eC, double eD, double eps, double p_bias,
    int N, double t_hor, double r_persist,
    const double *init_R, const double *init_x, int n_ic,
    uint64_t base_seed, int n_threads,
    int32_t *out_survived, double *out_r_end, double *out_x_end
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_ic) n_threads = n_ic;
    pthread_t *threads = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    wm_surv_job_t *jobs = (wm_surv_job_t *)malloc((size_t)n_threads * sizeof(wm_surv_job_t));

    int chunk = (n_ic + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        if (s >= n_ic) break;
        int e = s + chunk;
        if (e > n_ic) e = n_ic;
        jobs[t].T = T;
        jobs[t].eC = eC;
        jobs[t].eD = eD;
        jobs[t].eps = eps;
        jobs[t].p_bias = p_bias;
        jobs[t].N = N;
        jobs[t].t_hor = t_hor;
        jobs[t].r_persist = r_persist;
        jobs[t].init_R = init_R;
        jobs[t].init_x = init_x;
        jobs[t].start_idx = s;
        jobs[t].end_idx = e;
        jobs[t].base_seed = base_seed;
        jobs[t].out_survived = out_survived;
        jobs[t].out_r_end = out_r_end;
        jobs[t].out_x_end = out_x_end;
        pthread_create(&threads[t], NULL, wm_surv_worker, &jobs[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
    free(jobs);
}


/* ---------------- Kernel 3: Structured-network ABM (CSR graph) ---------------- */

typedef struct {
    double T;
    double eC;
    double eD;
    double eps;
    double p_bias;
    int N;
    const int32_t *row_ptr;
    const int32_t *col_idx;
    double t_end;
    int sample_stride;   /* if > 0, record trajectory every sample_stride steps */
    int n_samples;
    double r_persist;
    const double *init_R;
    const double *init_x;
    int start_idx;
    int end_idx;
    uint64_t base_seed;
    int32_t *out_survived;
    double *out_traj_R;  /* optional, shape (n_runs, n_samples) */
    double *out_traj_x;  /* optional, shape (n_runs, n_samples) */
    double *out_r_end;
    double *out_x_end;
} net_job_t;

static void *net_worker(void *arg) {
    net_job_t *job = (net_job_t *)arg;
    const double T = job->T;
    const double eC = job->eC;
    const double eD = job->eD;
    const double delta = eD - eC;
    const double eps = job->eps;
    const double p_bias = job->p_bias;
    const int N = job->N;
    const double invN = 1.0 / (double)N;
    const double dt = invN;
    const int64_t max_steps = (int64_t)llround(job->t_end * (double)N);
    const int32_t *row_ptr = job->row_ptr;
    const int32_t *col_idx = job->col_idx;
    const int stride = job->sample_stride;
    const int n_samples = job->n_samples;

    uint8_t *strat = (uint8_t *)malloc((size_t)N);
    int32_t *perm = (int32_t *)malloc((size_t)N * sizeof(int32_t));

    for (int run = job->start_idx; run < job->end_idx; ++run) {
        rng_t rng;
        rng_seed(&rng, job->base_seed + (uint64_t)run * 0x9e3779b97f4a7c15ULL + 73ULL);

        double R = job->init_R[run];
        int Nc = (int)llround(job->init_x[run] * (double)N);
        if (Nc < 0) Nc = 0;
        if (Nc > N) Nc = N;

        /* Randomly assign exactly Nc cooperators on the graph */
        for (int i = 0; i < N; ++i) perm[i] = i;
        for (int i = N - 1; i > 0; --i) {
            int j = (int)(rng_u64(&rng) % (uint64_t)(i + 1));
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        memset(strat, 0, (size_t)N);
        for (int i = 0; i < Nc; ++i) strat[perm[i]] = 1;

        int s_idx = 0;
        if (stride > 0 && job->out_traj_R != NULL && s_idx < n_samples) {
            job->out_traj_R[(size_t)run * (size_t)n_samples + 0] = R;
            job->out_traj_x[(size_t)run * (size_t)n_samples + 0] = (double)Nc * invN;
            s_idx = 1;
        }

        for (int64_t step = 1; step <= max_steps; ++step) {
            int m = (int)(rng_u64(&rng) % (uint64_t)N);
            uint8_t sm = strat[m];
            if (rng_uniform(&rng) < eps) {
                /* Autonomous exploration */
                uint8_t new_s = (rng_uniform(&rng) < p_bias) ? 1 : 0;
                if (new_s != sm) {
                    strat[m] = new_s;
                    Nc += (new_s == 1) ? 1 : -1;
                }
            } else {
                /* Local neighbor imitation */
                int start = row_ptr[m];
                int deg = row_ptr[m + 1] - start;
                if (deg > 0) {
                    int n = col_idx[start + (int)(rng_u64(&rng) % (uint64_t)deg)];
                    uint8_t sn = strat[n];
                    if (sn != sm) {
                        double p_switch = (sn == 1)
                            ? (0.5 + 0.5 * R * (1.0 - 2.0 * R))
                            : (0.5 - 0.5 * R * (1.0 - 2.0 * R));
                        if (rng_uniform(&rng) < p_switch) {
                            strat[m] = sn;
                            Nc += (sn == 1) ? 1 : -1;
                        }
                    }
                }
            }
            const double x_new = (double)Nc * invN;
            R = clip01(R + dt * T * R * (1.0 - R - (eD - delta * x_new)));
            if (stride > 0 && job->out_traj_R != NULL && (step % stride == 0) && s_idx < n_samples) {
                job->out_traj_R[(size_t)run * (size_t)n_samples + (size_t)s_idx] = R;
                job->out_traj_x[(size_t)run * (size_t)n_samples + (size_t)s_idx] = x_new;
                s_idx++;
            }
            if (stride <= 0 && R <= 1e-12) {
                R = 0.0;
                break;
            }
        }
        job->out_survived[run] = (R > job->r_persist) ? 1 : 0;
        job->out_r_end[run] = R;
        job->out_x_end[run] = (double)Nc * invN;
    }

    free(strat);
    free(perm);
    return NULL;
}

void network_abm_ensemble(
    double T, double eC, double eD, double eps, double p_bias,
    int N, const int32_t *row_ptr, const int32_t *col_idx,
    double t_end, int sample_stride, int n_samples, double r_persist,
    const double *init_R, const double *init_x, int n_runs,
    uint64_t base_seed, int n_threads,
    int32_t *out_survived, double *out_traj_R, double *out_traj_x,
    double *out_r_end, double *out_x_end
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_runs) n_threads = n_runs;
    pthread_t *threads = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    net_job_t *jobs = (net_job_t *)malloc((size_t)n_threads * sizeof(net_job_t));

    int chunk = (n_runs + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        if (s >= n_runs) break;
        int e = s + chunk;
        if (e > n_runs) e = n_runs;
        jobs[t].T = T;
        jobs[t].eC = eC;
        jobs[t].eD = eD;
        jobs[t].eps = eps;
        jobs[t].p_bias = p_bias;
        jobs[t].N = N;
        jobs[t].row_ptr = row_ptr;
        jobs[t].col_idx = col_idx;
        jobs[t].t_end = t_end;
        jobs[t].sample_stride = sample_stride;
        jobs[t].n_samples = n_samples;
        jobs[t].r_persist = r_persist;
        jobs[t].init_R = init_R;
        jobs[t].init_x = init_x;
        jobs[t].start_idx = s;
        jobs[t].end_idx = e;
        jobs[t].base_seed = base_seed;
        jobs[t].out_survived = out_survived;
        jobs[t].out_traj_R = out_traj_R;
        jobs[t].out_traj_x = out_traj_x;
        jobs[t].out_r_end = out_r_end;
        jobs[t].out_x_end = out_x_end;
        pthread_create(&threads[t], NULL, net_worker, &jobs[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
    free(jobs);
}
/* ---------------- Kernel 4: Structured-network MFPT & collapse probability ---------------- */

typedef struct {
    double T;
    double eC;
    double eD;
    double eps;
    double p_bias;
    int N;
    const int32_t *row_ptr;
    const int32_t *col_idx;
    double R0;
    int Nc0;
    double t_max;
    double r_thresh;
    int run_start;
    int run_end;
    uint64_t base_seed;
    double *out_taus;
    int32_t *out_collapsed;
    double *out_r_end;
    double *out_x_end;
} net_mfpt_job_t;

static void *net_mfpt_worker(void *arg) {
    net_mfpt_job_t *job = (net_mfpt_job_t *)arg;
    const double T = job->T;
    const double eC = job->eC;
    const double eD = job->eD;
    const double delta = eD - eC;
    const double eps = job->eps;
    const double p_bias = job->p_bias;
    const int N = job->N;
    const double invN = 1.0 / (double)N;
    const double dt = invN;
    const double r_thresh = job->r_thresh;
    const int64_t max_steps = (int64_t)llround(job->t_max * (double)N);
    const int32_t *row_ptr = job->row_ptr;
    const int32_t *col_idx = job->col_idx;

    uint8_t *strat = (uint8_t *)malloc((size_t)N);
    int32_t *perm = (int32_t *)malloc((size_t)N * sizeof(int32_t));

    for (int run = job->run_start; run < job->run_end; ++run) {
        rng_t rng;
        rng_seed(&rng, job->base_seed + (uint64_t)run * 0x9e3779b97f4a7c15ULL + 101ULL);

        double R = job->R0;
        int Nc = job->Nc0;
        for (int i = 0; i < N; ++i) perm[i] = i;
        for (int i = N - 1; i > 0; --i) {
            int j = (int)(rng_u64(&rng) % (uint64_t)(i + 1));
            int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        memset(strat, 0, (size_t)N);
        for (int i = 0; i < Nc; ++i) strat[perm[i]] = 1;

        double tau = job->t_max;
        int32_t collapsed = 0;

        for (int64_t step = 1; step <= max_steps; ++step) {
            int m = (int)(rng_u64(&rng) % (uint64_t)N);
            uint8_t sm = strat[m];
            if (rng_uniform(&rng) < eps) {
                uint8_t new_s = (rng_uniform(&rng) < p_bias) ? 1 : 0;
                if (new_s != sm) {
                    strat[m] = new_s;
                    Nc += (new_s == 1) ? 1 : -1;
                }
            } else {
                int start = row_ptr[m];
                int deg = row_ptr[m + 1] - start;
                if (deg > 0) {
                    int n = col_idx[start + (int)(rng_u64(&rng) % (uint64_t)deg)];
                    uint8_t sn = strat[n];
                    if (sn != sm) {
                        double p_switch = (sn == 1)
                            ? (0.5 + 0.5 * R * (1.0 - 2.0 * R))
                            : (0.5 - 0.5 * R * (1.0 - 2.0 * R));
                        if (rng_uniform(&rng) < p_switch) {
                            strat[m] = sn;
                            Nc += (sn == 1) ? 1 : -1;
                        }
                    }
                }
            }
            const double x_new = (double)Nc * invN;
            R = clip01(R + dt * T * R * (1.0 - R - (eD - delta * x_new)));
            if (R <= r_thresh) {
                tau = (double)step * dt;
                collapsed = 1;
                break;
            }
        }
        job->out_taus[run] = tau;
        job->out_collapsed[run] = collapsed;
        job->out_r_end[run] = R;
        job->out_x_end[run] = (double)Nc * invN;
    }

    free(strat);
    free(perm);
    return NULL;
}

void network_mfpt(
    double T, double eC, double eD, double eps, double p_bias,
    int N, const int32_t *row_ptr, const int32_t *col_idx,
    double R0, int Nc0, double t_max, double r_thresh,
    int n_runs, uint64_t base_seed, int n_threads,
    double *out_taus, int32_t *out_collapsed, double *out_r_end, double *out_x_end
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_runs) n_threads = n_runs;
    pthread_t *threads = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    net_mfpt_job_t *jobs = (net_mfpt_job_t *)malloc((size_t)n_threads * sizeof(net_mfpt_job_t));

    int chunk = (n_runs + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        if (s >= n_runs) break;
        int e = s + chunk;
        if (e > n_runs) e = n_runs;
        jobs[t].T = T;
        jobs[t].eC = eC;
        jobs[t].eD = eD;
        jobs[t].eps = eps;
        jobs[t].p_bias = p_bias;
        jobs[t].N = N;
        jobs[t].row_ptr = row_ptr;
        jobs[t].col_idx = col_idx;
        jobs[t].R0 = R0;
        jobs[t].Nc0 = Nc0;
        jobs[t].t_max = t_max;
        jobs[t].r_thresh = r_thresh;
        jobs[t].run_start = s;
        jobs[t].run_end = e;
        jobs[t].base_seed = base_seed;
        jobs[t].out_taus = out_taus;
        jobs[t].out_collapsed = out_collapsed;
        jobs[t].out_r_end = out_r_end;
        jobs[t].out_x_end = out_x_end;
        pthread_create(&threads[t], NULL, net_mfpt_worker, &jobs[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
    free(jobs);
}
/* ---------------- Kernel 5: Well-mixed MFPT with multiplicative ecological noise ---------------- */

static inline double rng_normal(rng_t *r, int *has_spare, double *spare) {
    if (*has_spare) {
        *has_spare = 0;
        return *spare;
    }
    double u1 = rng_uniform(r);
    if (u1 < 1e-15) u1 = 1e-15;
    double u2 = rng_uniform(r);
    double mag = sqrt(-2.0 * log(u1));
    *spare = mag * sin(6.28318530717958647692 * u2);
    *has_spare = 1;
    return mag * cos(6.28318530717958647692 * u2);
}

typedef struct {
    double T;
    double eC;
    double eD;
    double eps;
    double p_bias;
    double sigma_R;  /* multiplicative ecological noise: dR = ... + (sigma_R / sqrt(N)) * R * dW_R */
    int N;
    double R0;
    int Nc0;
    double t_max;
    double r_thresh;
    int run_start;
    int run_end;
    uint64_t base_seed;
    double *out_taus;
    int32_t *out_collapsed;
} wm_econoise_job_t;

static void *wm_econoise_worker(void *arg) {
    wm_econoise_job_t *job = (wm_econoise_job_t *)arg;
    const double T = job->T;
    const double eC = job->eC;
    const double eD = job->eD;
    const double delta = eD - eC;
    const double eps = job->eps;
    const double one_m_eps = 1.0 - eps;
    const double eps_p = eps * job->p_bias;
    const double eps_q = eps * (1.0 - job->p_bias);
    const int N = job->N;
    const double invN = 1.0 / (double)N;
    const double invNm1 = 1.0 / (double)(N - 1);
    const double dt = invN;
    /* Effective ecological noise intensity sigma_R * sqrt(dt / N) = sigma_R / N per micro-step */
    const double noise_step = job->sigma_R * invN;
    const double r_thresh = job->r_thresh;
    const int64_t max_steps = (int64_t)llround(job->t_max * (double)N);

    for (int run = job->run_start; run < job->run_end; ++run) {
        rng_t rng;
        rng_seed(&rng, job->base_seed + (uint64_t)run * 0x9e3779b97f4a7c15ULL + 137ULL);
        int has_spare = 0;
        double spare = 0.0;
        double R = job->R0;
        int Nc = job->Nc0;
        double tau = job->t_max;
        int32_t collapsed = 0;

        for (int64_t step = 1; step <= max_steps; ++step) {
            const double x = (double)Nc * invN;
            const double omx = 1.0 - x;
            const double p_dc = 0.5 + 0.5 * R * (1.0 - 2.0 * R);
            const double p_cd = 1.0 - p_dc;
            const double pair = one_m_eps * x * (double)(N - Nc) * invNm1;
            const double tp = pair * p_dc + eps_p * omx;
            const double tm = pair * p_cd + eps_q * x;

            const double u = rng_uniform(&rng);
            if (u < tp) {
                Nc += 1;
            } else if (u < tp + tm) {
                Nc -= 1;
            }
            const double x_new = (double)Nc * invN;
            const double z = rng_normal(&rng, &has_spare, &spare);
            R = clip01(R + dt * T * R * (1.0 - R - (eD - delta * x_new)) + noise_step * R * z);
            if (R <= r_thresh) {
                tau = (double)step * dt;
                collapsed = 1;
                break;
            }
        }
        job->out_taus[run] = tau;
        job->out_collapsed[run] = collapsed;
    }
    return NULL;
}

void wellmixed_mfpt_econoise(
    double T, double eC, double eD, double eps, double p_bias, double sigma_R,
    int N, double R0, int Nc0, double t_max, double r_thresh,
    int n_runs, uint64_t base_seed, int n_threads,
    double *out_taus, int32_t *out_collapsed
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_runs) n_threads = n_runs;
    pthread_t *threads = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    wm_econoise_job_t *jobs = (wm_econoise_job_t *)malloc((size_t)n_threads * sizeof(wm_econoise_job_t));

    int chunk = (n_runs + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        if (s >= n_runs) break;
        int e = s + chunk;
        if (e > n_runs) e = n_runs;
        jobs[t].T = T;
        jobs[t].eC = eC;
        jobs[t].eD = eD;
        jobs[t].eps = eps;
        jobs[t].p_bias = p_bias;
        jobs[t].sigma_R = sigma_R;
        jobs[t].N = N;
        jobs[t].R0 = R0;
        jobs[t].Nc0 = Nc0;
        jobs[t].t_max = t_max;
        jobs[t].r_thresh = r_thresh;
        jobs[t].run_start = s;
        jobs[t].run_end = e;
        jobs[t].base_seed = base_seed;
        jobs[t].out_taus = out_taus;
        jobs[t].out_collapsed = out_collapsed;
        pthread_create(&threads[t], NULL, wm_econoise_worker, &jobs[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
    free(jobs);
}

/* ---------------- Kernel 6: Well-mixed MFPT with 3 paired cutoffs on identical trajectories ---------------- */

typedef struct {
    double T;
    double eC;
    double eD;
    double eps;
    double p_bias;
    int N;
    double R0;
    int Nc0;
    double t_max;
    double r_th0;  /* largest cutoff, e.g. 0.03 */
    double r_th1;  /* medium cutoff, e.g. 0.01 */
    double r_th2;  /* smallest cutoff, e.g. 0.001 */
    int run_start;
    int run_end;
    uint64_t base_seed;
    double *out_tau0;
    double *out_tau1;
    double *out_tau2;
    int32_t *out_coll0;
    int32_t *out_coll1;
    int32_t *out_coll2;
} wm_paired_job_t;

static void *wm_paired_worker(void *arg) {
    wm_paired_job_t *job = (wm_paired_job_t *)arg;
    const double T = job->T;
    const double eC = job->eC;
    const double eD = job->eD;
    const double delta = eD - eC;
    const double eps = job->eps;
    const double one_m_eps = 1.0 - eps;
    const double eps_p = eps * job->p_bias;
    const double eps_q = eps * (1.0 - job->p_bias);
    const int N = job->N;
    const double invN = 1.0 / (double)N;
    const double invNm1 = 1.0 / (double)(N - 1);
    const double dt = invN;
    const double th0 = job->r_th0;
    const double th1 = job->r_th1;
    const double th2 = job->r_th2;
    const int64_t max_steps = (int64_t)llround(job->t_max * (double)N);

    for (int run = job->run_start; run < job->run_end; ++run) {
        rng_t rng;
        rng_seed(&rng, job->base_seed + (uint64_t)run * 0x9e3779b97f4a7c15ULL + 251ULL);
        double R = job->R0;
        int Nc = job->Nc0;
        double t0 = job->t_max, t1 = job->t_max, t2 = job->t_max;
        int32_t c0 = 0, c1 = 0, c2 = 0;

        for (int64_t step = 1; step <= max_steps; ++step) {
            const double x = (double)Nc * invN;
            const double omx = 1.0 - x;
            const double p_dc = 0.5 + 0.5 * R * (1.0 - 2.0 * R);
            const double p_cd = 1.0 - p_dc;
            const double pair = one_m_eps * x * (double)(N - Nc) * invNm1;
            const double tp = pair * p_dc + eps_p * omx;
            const double tm = pair * p_cd + eps_q * x;

            const double u = rng_uniform(&rng);
            if (u < tp) {
                Nc += 1;
            } else if (u < tp + tm) {
                Nc -= 1;
            }
            const double x_new = (double)Nc * invN;
            R = clip01(R + dt * T * R * (1.0 - R - (eD - delta * x_new)));
            if (!c0 && R <= th0) {
                t0 = (double)step * dt;
                c0 = 1;
            }
            if (!c1 && R <= th1) {
                t1 = (double)step * dt;
                c1 = 1;
            }
            if (!c2 && R <= th2) {
                t2 = (double)step * dt;
                c2 = 1;
            }
            if (c0 && c1 && c2) {
                break;
            }
        }
        job->out_tau0[run] = t0;
        job->out_tau1[run] = t1;
        job->out_tau2[run] = t2;
        job->out_coll0[run] = c0;
        job->out_coll1[run] = c1;
        job->out_coll2[run] = c2;
    }
    return NULL;
}

void wellmixed_mfpt_paired_cutoffs(
    double T, double eC, double eD, double eps, double p_bias,
    int N, double R0, int Nc0, double t_max,
    double r_th0, double r_th1, double r_th2,
    int n_runs, uint64_t base_seed, int n_threads,
    double *out_tau0, double *out_tau1, double *out_tau2,
    int32_t *out_coll0, int32_t *out_coll1, int32_t *out_coll2
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_runs) n_threads = n_runs;
    pthread_t *threads = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    wm_paired_job_t *jobs = (wm_paired_job_t *)malloc((size_t)n_threads * sizeof(wm_paired_job_t));

    int chunk = (n_runs + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        if (s >= n_runs) break;
        int e = s + chunk;
        if (e > n_runs) e = n_runs;
        jobs[t].T = T;
        jobs[t].eC = eC;
        jobs[t].eD = eD;
        jobs[t].eps = eps;
        jobs[t].p_bias = p_bias;
        jobs[t].N = N;
        jobs[t].R0 = R0;
        jobs[t].Nc0 = Nc0;
        jobs[t].t_max = t_max;
        jobs[t].r_th0 = r_th0;
        jobs[t].r_th1 = r_th1;
        jobs[t].r_th2 = r_th2;
        jobs[t].run_start = s;
        jobs[t].run_end = e;
        jobs[t].base_seed = base_seed;
        jobs[t].out_tau0 = out_tau0;
        jobs[t].out_tau1 = out_tau1;
        jobs[t].out_tau2 = out_tau2;
        jobs[t].out_coll0 = out_coll0;
        jobs[t].out_coll1 = out_coll1;
        jobs[t].out_coll2 = out_coll2;
        pthread_create(&threads[t], NULL, wm_paired_worker, &jobs[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
    free(jobs);
}

/* ---------------- Kernel 7: Network MFPT with direct active C-D link measurement ---------------- */

typedef struct {
    double T;
    double eC;
    double eD;
    double eps;
    double p_bias;
    int N;
    const int32_t *row_ptr;
    const int32_t *col_idx;
    double R0;
    int Nc0;
    double t_max;
    double r_thresh;
    int run_start;
    int run_end;
    uint64_t base_seed;
    double *out_taus;
    int32_t *out_collapsed;
    double *out_eta_samp;
    double *out_eta_edge;
    double *out_x_meta;
    double *out_r_meta;
    int32_t *out_meta_samples;
} net_links_job_t;

static void *net_links_worker(void *arg) {
    net_links_job_t *job = (net_links_job_t *)arg;
    const double T = job->T;
    const double eC = job->eC;
    const double eD = job->eD;
    const double delta = eD - eC;
    const double eps = job->eps;
    const double p_bias = job->p_bias;
    const int N = job->N;
    const double invN = 1.0 / (double)N;
    const double dt = invN;
    const double r_thresh = job->r_thresh;
    const int64_t max_steps = (int64_t)llround(job->t_max * (double)N);
    const int32_t *row_ptr = job->row_ptr;
    const int32_t *col_idx = job->col_idx;
    const double inv_total_dir_edges = (row_ptr[N] > 0) ? (1.0 / (double)row_ptr[N]) : 0.0;
    const int64_t sample_stride = (int64_t)(5 * N);  /* measure active-link ratio every 5 time units */
    const int64_t burnin_steps = (int64_t)(10 * N);

    uint8_t *strat = (uint8_t *)malloc((size_t)N);
    int32_t *perm = (int32_t *)malloc((size_t)N * sizeof(int32_t));

    for (int run = job->run_start; run < job->run_end; ++run) {
        rng_t rng;
        rng_seed(&rng, job->base_seed + (uint64_t)run * 0x9e3779b97f4a7c15ULL + 331ULL);

        for (int i = 0; i < N; ++i) {
            perm[i] = i;
            strat[i] = 0;
        }
        int Nc = job->Nc0;
        if (Nc < 0) Nc = 0;
        if (Nc > N) Nc = N;
        for (int i = 0; i < Nc; ++i) {
            int j = i + (int)(rng_u64(&rng) % (uint64_t)(N - i));
            int32_t tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
            strat[perm[i]] = 1;
        }

        double R = job->R0;
        double tau = job->t_max;
        int32_t collapsed = 0;
        double sum_eta_samp = 0.0;
        double sum_eta_edge = 0.0;
        double sum_x = 0.0;
        double sum_r = 0.0;
        int32_t n_meta = 0;

        for (int64_t step = 1; step <= max_steps; ++step) {
            int m = (int)(rng_u64(&rng) % (uint64_t)N);
            uint8_t sm = strat[m];
            if (rng_uniform(&rng) < eps) {
                uint8_t new_s = (rng_uniform(&rng) < p_bias) ? 1 : 0;
                if (new_s != sm) {
                    strat[m] = new_s;
                    Nc += (new_s == 1) ? 1 : -1;
                }
            } else {
                int start = row_ptr[m];
                int deg = row_ptr[m + 1] - start;
                if (deg > 0) {
                    int n = col_idx[start + (int)(rng_u64(&rng) % (uint64_t)deg)];
                    uint8_t sn = strat[n];
                    if (sn != sm) {
                        double p_switch = (sn == 1)
                            ? (0.5 + 0.5 * R * (1.0 - 2.0 * R))
                            : (0.5 - 0.5 * R * (1.0 - 2.0 * R));
                        if (rng_uniform(&rng) < p_switch) {
                            strat[m] = sn;
                            Nc += (sn == 1) ? 1 : -1;
                        }
                    }
                }
            }
            const double x_new = (double)Nc * invN;
            R = clip01(R + dt * T * R * (1.0 - R - (eD - delta * x_new)));
            if (R <= r_thresh) {
                tau = (double)step * dt;
                collapsed = 1;
                break;
            }
            if (step >= burnin_steps && (step % sample_stride == 0) && R > 0.12 && Nc > 0 && Nc < N) {
                double p_opp_samp = 0.0;
                int64_t opp_dir_edges = 0;
                for (int u = 0; u < N; ++u) {
                    uint8_t su = strat[u];
                    int s0 = row_ptr[u];
                    int s1 = row_ptr[u + 1];
                    int deg_u = s1 - s0;
                    if (deg_u > 0) {
                        int opp_u = 0;
                        for (int k = s0; k < s1; ++k) {
                            if (strat[col_idx[k]] != su) opp_u++;
                        }
                        p_opp_samp += (double)opp_u / (double)deg_u;
                        opp_dir_edges += opp_u;
                    }
                }
                double denom = 2.0 * x_new * (1.0 - x_new);
                if (denom > 1e-6) {
                    sum_eta_samp += (p_opp_samp * invN) / denom;
                    sum_eta_edge += ((double)opp_dir_edges * inv_total_dir_edges) / denom;
                    sum_x += x_new;
                    sum_r += R;
                    n_meta += 1;
                }
            }
        }
        job->out_taus[run] = tau;
        job->out_collapsed[run] = collapsed;
        job->out_eta_samp[run] = (n_meta > 0) ? (sum_eta_samp / (double)n_meta) : NAN;
        job->out_eta_edge[run] = (n_meta > 0) ? (sum_eta_edge / (double)n_meta) : NAN;
        job->out_x_meta[run] = (n_meta > 0) ? (sum_x / (double)n_meta) : NAN;
        job->out_r_meta[run] = (n_meta > 0) ? (sum_r / (double)n_meta) : NAN;
        job->out_meta_samples[run] = n_meta;
    }

    free(strat);
    free(perm);
    return NULL;
}

void network_mfpt_with_links(
    double T, double eC, double eD, double eps, double p_bias,
    int N, const int32_t *row_ptr, const int32_t *col_idx,
    double R0, int Nc0, double t_max, double r_thresh,
    int n_runs, uint64_t base_seed, int n_threads,
    double *out_taus, int32_t *out_collapsed,
    double *out_eta_samp, double *out_eta_edge,
    double *out_x_meta, double *out_r_meta, int32_t *out_meta_samples
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_runs) n_threads = n_runs;
    pthread_t *threads = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    net_links_job_t *jobs = (net_links_job_t *)malloc((size_t)n_threads * sizeof(net_links_job_t));

    int chunk = (n_runs + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        if (s >= n_runs) break;
        int e = s + chunk;
        if (e > n_runs) e = n_runs;
        jobs[t].T = T;
        jobs[t].eC = eC;
        jobs[t].eD = eD;
        jobs[t].eps = eps;
        jobs[t].p_bias = p_bias;
        jobs[t].N = N;
        jobs[t].row_ptr = row_ptr;
        jobs[t].col_idx = col_idx;
        jobs[t].R0 = R0;
        jobs[t].Nc0 = Nc0;
        jobs[t].t_max = t_max;
        jobs[t].r_thresh = r_thresh;
        jobs[t].run_start = s;
        jobs[t].run_end = e;
        jobs[t].base_seed = base_seed;
        jobs[t].out_taus = out_taus;
        jobs[t].out_collapsed = out_collapsed;
        jobs[t].out_eta_samp = out_eta_samp;
        jobs[t].out_eta_edge = out_eta_edge;
        jobs[t].out_x_meta = out_x_meta;
        jobs[t].out_r_meta = out_r_meta;
        jobs[t].out_meta_samples = out_meta_samples;
        pthread_create(&threads[t], NULL, net_links_worker, &jobs[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
    free(jobs);
}

/* ---------------- Kernel 8: Well-mixed MFPT with arbitrary IC array & 3 paired cutoffs ---------------- */

typedef struct {
    double T;
    double eC;
    double eD;
    double eps;
    double p_bias;
    int N;
    const double *init_R;
    const double *init_x;
    double t_max;
    double r_th0;  /* largest cutoff, e.g. 0.03 */
    double r_th1;  /* medium cutoff, e.g. 0.01 */
    double r_th2;  /* smallest cutoff, e.g. 0.001 */
    int run_start;
    int run_end;
    uint64_t base_seed;
    double *out_tau0;
    double *out_tau1;
    double *out_tau2;
    int32_t *out_coll0;
    int32_t *out_coll1;
    int32_t *out_coll2;
} wm_ic_paired_job_t;

static void *wm_ic_paired_worker(void *arg) {
    wm_ic_paired_job_t *job = (wm_ic_paired_job_t *)arg;
    const double T = job->T;
    const double eC = job->eC;
    const double eD = job->eD;
    const double delta = eD - eC;
    const double eps = job->eps;
    const double one_m_eps = 1.0 - eps;
    const double eps_p = eps * job->p_bias;
    const double eps_q = eps * (1.0 - job->p_bias);
    const int N = job->N;
    const double invN = 1.0 / (double)N;
    const double invNm1 = 1.0 / (double)(N - 1);
    const double dt = invN;
    const double th0 = job->r_th0;
    const double th1 = job->r_th1;
    const double th2 = job->r_th2;
    const int64_t max_steps = (int64_t)llround(job->t_max * (double)N);

    for (int run = job->run_start; run < job->run_end; ++run) {
        rng_t rng;
        rng_seed(&rng, job->base_seed + (uint64_t)run * 0x9e3779b97f4a7c15ULL + 409ULL);
        double R = job->init_R[run];
        int Nc = (int)llround(job->init_x[run] * (double)N);
        if (Nc < 0) Nc = 0;
        if (Nc > N) Nc = N;

        double t0 = job->t_max, t1 = job->t_max, t2 = job->t_max;
        int32_t c0 = 0, c1 = 0, c2 = 0;
        if (R <= th0) { t0 = 0.0; c0 = 1; }
        if (R <= th1) { t1 = 0.0; c1 = 1; }
        if (R <= th2) { t2 = 0.0; c2 = 1; }

        if (!(c0 && c1 && c2)) {
            for (int64_t step = 1; step <= max_steps; ++step) {
                const double x = (double)Nc * invN;
                const double omx = 1.0 - x;
                const double p_dc = 0.5 + 0.5 * R * (1.0 - 2.0 * R);
                const double p_cd = 1.0 - p_dc;
                const double pair = one_m_eps * x * (double)(N - Nc) * invNm1;
                const double tp = pair * p_dc + eps_p * omx;
                const double tm = pair * p_cd + eps_q * x;

                const double u = rng_uniform(&rng);
                if (u < tp) {
                    Nc += 1;
                } else if (u < tp + tm) {
                    Nc -= 1;
                }
                const double x_new = (double)Nc * invN;
                R = clip01(R + dt * T * R * (1.0 - R - (eD - delta * x_new)));
                if (!c0 && R <= th0) { t0 = (double)step * dt; c0 = 1; }
                if (!c1 && R <= th1) { t1 = (double)step * dt; c1 = 1; }
                if (!c2 && R <= th2) { t2 = (double)step * dt; c2 = 1; }
                if (c0 && c1 && c2) break;
            }
        }
        job->out_tau0[run] = t0;
        job->out_tau1[run] = t1;
        job->out_tau2[run] = t2;
        job->out_coll0[run] = c0;
        job->out_coll1[run] = c1;
        job->out_coll2[run] = c2;
    }
    return NULL;
}

void wellmixed_mfpt_ic_paired(
    double T, double eC, double eD, double eps, double p_bias,
    int N, const double *init_R, const double *init_x, double t_max,
    double r_th0, double r_th1, double r_th2,
    int n_runs, uint64_t base_seed, int n_threads,
    double *out_tau0, double *out_tau1, double *out_tau2,
    int32_t *out_coll0, int32_t *out_coll1, int32_t *out_coll2
) {
    if (n_threads < 1) n_threads = 1;
    if (n_threads > n_runs) n_threads = n_runs;
    pthread_t *threads = (pthread_t *)malloc((size_t)n_threads * sizeof(pthread_t));
    wm_ic_paired_job_t *jobs = (wm_ic_paired_job_t *)malloc((size_t)n_threads * sizeof(wm_ic_paired_job_t));

    int chunk = (n_runs + n_threads - 1) / n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; ++t) {
        int s = t * chunk;
        if (s >= n_runs) break;
        int e = s + chunk;
        if (e > n_runs) e = n_runs;
        jobs[t].T = T;
        jobs[t].eC = eC;
        jobs[t].eD = eD;
        jobs[t].eps = eps;
        jobs[t].p_bias = p_bias;
        jobs[t].N = N;
        jobs[t].init_R = init_R;
        jobs[t].init_x = init_x;
        jobs[t].t_max = t_max;
        jobs[t].r_th0 = r_th0;
        jobs[t].r_th1 = r_th1;
        jobs[t].r_th2 = r_th2;
        jobs[t].run_start = s;
        jobs[t].run_end = e;
        jobs[t].base_seed = base_seed;
        jobs[t].out_tau0 = out_tau0;
        jobs[t].out_tau1 = out_tau1;
        jobs[t].out_tau2 = out_tau2;
        jobs[t].out_coll0 = out_coll0;
        jobs[t].out_coll1 = out_coll1;
        jobs[t].out_coll2 = out_coll2;
        pthread_create(&threads[t], NULL, wm_ic_paired_worker, &jobs[t]);
        launched++;
    }
    for (int t = 0; t < launched; ++t) {
        pthread_join(threads[t], NULL);
    }
    free(threads);
    free(jobs);
}
