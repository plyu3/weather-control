/* weather_control: the models, their adjoints and the RL runs.

   Models:
     Lorenz-63:   3 variables, sigma 10, rho 28, beta 8/3; regime value X.
     Holton-Mass: 75 variables (Re Psi, Im Psi, U at 25 levels); parameters in hm_params.h, written by build.py;
                  regime value U30 (m/s).
   One model step: s <- RK4_h(s + dx) + noise_scale F xi, with a perturbation dx and standard-normal noise xi.
   The target regime is regime value >= threshold.

   Functions (double precision, row-major arrays; `threads` POSIX threads share the members, episodes or states):
     rc_step, rc_run        one step; a long run without control
     rc_forward             many states, each with its own noise (for the forecast uncertainty B)
     rc_distance_gradient   MPC: the forecasts' mean distance below the threshold and, if asked, its exact (adjoint)
                            gradient
     rc_episodes            RL: episodes of the policy, each with its own parameters
   MPC's gradient adds up the threads' sums, so the number of threads can change its last digits. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include "hm_params.h"

#define DMAX 75
#define BLOW_UP 1e6

typedef struct {
    int model, D;                    /* model 0 Lorenz-63, 1 Holton-Mass; number of state variables */
    double h, noise_scale, threshold, regime_scale;
    int regime_index;                /* regime value = state[regime_index] * regime_scale */
    const double *Fn;                /* F (D, 3) */
} Model;

/* ------------------------------------------------------------------ tendencies and their transposed Jacobians */
static void l63_f(const double *s, double *o) {
    o[0] = 10.0 * (s[1] - s[0]); o[1] = s[0] * (28.0 - s[2]) - s[1]; o[2] = s[0] * s[1] - 8.0 / 3.0 * s[2];
}
/* o = J(s)^T v */
static void l63_jt(const double *s, const double *v, double *o) {
    o[0] = -10.0 * v[0] + (28.0 - s[2]) * v[1] + s[1] * v[2];
    o[1] = 10.0 * v[0] - v[1] + s[0] * v[2];
    o[2] = -s[0] * v[1] - 8.0 / 3.0 * v[2];
}
static void sp(const double *val, const int *col, const int *start, const double *x, const double *add, double *y) {
    for (int i = 0; i < NL; i++) {
        double t = add ? add[i] : 0.0;
        for (int k = start[i]; k < start[i + 1]; k++) t += val[k] * x[col[k]];
        y[i] = t;
    }
}
/* y += A^T v for a sparse-row matrix */
static void spt(const double *val, const int *col, const int *start, const double *v, double *y) {
    for (int i = 0; i < NL; i++) for (int k = start[i]; k < start[i + 1]; k++) y[col[k]] += val[k] * v[i];
}
static void dn(const double *A, const double *x, double *y) {
    for (int i = 0; i < NL; i++) { double t = 0.0; for (int j = 0; j < NL; j++) t += A[i * NL + j] * x[j]; y[i] = t; }
}
static void dnt(const double *A, const double *v, double *y) {
    for (int j = 0; j < NL; j++) y[j] = 0.0;
    for (int i = 0; i < NL; i++) { double vi = v[i]; for (int j = 0; j < NL; j++) y[j] += A[i * NL + j] * vi; }
}
#define SP(n, x, add, y) sp(n##_val, n##_col, n##_start, x, add, y)
#define SPT(n, v, y) spt(n##_val, n##_col, n##_start, v, y)
typedef struct { double Rs[NL], Rc[NL], Is[NL], Ic[NL], Us[NL], Uc[NL], mft[NL]; } HMParts;
static void hm_parts(const double *s, HMParts *p) {
    const double *R = s, *Im = s + NL, *U = s + 2 * NL;
    SP(wave_first_derivative, R, wave_first_boundary_term, p->Rs);
    SP(wave_second_derivative, R, wave_second_boundary_term, p->Rc);
    SP(wave_first_derivative, Im, 0, p->Is);
    SP(wave_second_derivative, Im, 0, p->Ic);
    SP(wind_first_derivative, U, wind_first_boundary_term, p->Us);
    SP(wind_second_derivative, U, wind_second_boundary_term, p->Uc);
    for (int i = 0; i < NL; i++) p->mft[i] = mean_flow_factor * U[i] - p->Us[i] + p->Uc[i];
}
static void hm_f(const double *s, double *out) {
    const double *R = s, *Im = s + NL, *U = s + 2 * NL; HMParts p; hm_parts(s, &p);
    double rf[NL], imf[NL], uf[NL];
    for (int i = 0; i < NL; i++) {
        rf[i] = wave_damping_rate[i] * R[i] + wave_rotation_rate * Im[i] - cooling_rate_gradient[i] * p.Rs[i]
              - cooling_rate[i] * p.Rc[i] - wave_wind_coupling * Im[i] * p.mft[i] + wave_wind_coupling * U[i] * p.Ic[i];
        imf[i] = wave_damping_rate[i] * Im[i] - wave_rotation_rate * R[i] - cooling_rate_gradient[i] * p.Is[i]
               - cooling_rate[i] * p.Ic[i] + wave_wind_coupling * R[i] * p.mft[i] - wave_wind_coupling * U[i] * p.Rc[i];
        uf[i] = wind_relaxation_forcing[i] - cooling_gradient_minus_rate[i] * p.Us[i] - cooling_rate[i] * p.Uc[i]
              + wave_flux_factor[i] * (Im[i] * p.Rc[i] - R[i] * p.Ic[i]);
    }
    dn(wave_operator_inverse, rf, out); dn(wave_operator_inverse, imf, out + NL); dn(wind_operator_inverse, uf, out + 2 * NL);
}
/* o = J(s)^T v for the Holton-Mass tendency (reverse of hm_f line by line) */
static void hm_jt(const double *s, const double *v, double *o) {
    const double *R = s, *Im = s + NL, *U = s + 2 * NL; HMParts p; hm_parts(s, &p);
    double a[NL], b[NL], c[NL];
    dnt(wave_operator_inverse, v, a); dnt(wave_operator_inverse, v + NL, b); dnt(wind_operator_inverse, v + 2 * NL, c);
    double *gR = o, *gI = o + NL, *gU = o + 2 * NL;
    double gRs[NL], gRc[NL], gIs[NL], gIc[NL], gUs[NL], gUc[NL];
    const double w = wave_wind_coupling;
    for (int i = 0; i < NL; i++) {
        double gm = -w * Im[i] * a[i] + w * R[i] * b[i];          /* adjoint of mft */
        gR[i] = wave_damping_rate[i] * a[i] - wave_rotation_rate * b[i] + w * p.mft[i] * b[i] - wave_flux_factor[i] * p.Ic[i] * c[i];
        gI[i] = wave_rotation_rate * a[i] - w * p.mft[i] * a[i] + wave_damping_rate[i] * b[i] + wave_flux_factor[i] * p.Rc[i] * c[i];
        gU[i] = w * p.Ic[i] * a[i] - w * p.Rc[i] * b[i] + mean_flow_factor * gm;
        gRs[i] = -cooling_rate_gradient[i] * a[i];
        gRc[i] = -cooling_rate[i] * a[i] - w * U[i] * b[i] + wave_flux_factor[i] * Im[i] * c[i];
        gIs[i] = -cooling_rate_gradient[i] * b[i];
        gIc[i] = w * U[i] * a[i] - cooling_rate[i] * b[i] - wave_flux_factor[i] * R[i] * c[i];
        gUs[i] = -cooling_gradient_minus_rate[i] * c[i] - gm;
        gUc[i] = -cooling_rate[i] * c[i] + gm;
    }
    SPT(wave_first_derivative, gRs, gR); SPT(wave_second_derivative, gRc, gR);
    SPT(wave_first_derivative, gIs, gI); SPT(wave_second_derivative, gIc, gI);
    SPT(wind_first_derivative, gUs, gU); SPT(wind_second_derivative, gUc, gU);
}
static void f(int model, const double *s, double *o) { if (model == 0) l63_f(s, o); else hm_f(s, o); }
static void jt(int model, const double *s, const double *v, double *o) { if (model == 0) l63_jt(s, v, o); else hm_jt(s, v, o); }

/* ------------------------------------------------------------------ one step and its adjoint */
/* x0 = s + dx (dx may be NULL), then the RK4 stages x0, y2, y3, y4 (stored in Y, 4 x D, if not NULL) */
static void step(const Model *m, const double *s, const double *dx, const double *xi, double *out, double *Y) {
    const int D = m->D; double k1[DMAX], k2[DMAX], k3[DMAX], k4[DMAX], x0[DMAX], y[DMAX];
    for (int i = 0; i < D; i++) x0[i] = s[i] + (dx ? dx[i] : 0.0);
    f(m->model, x0, k1);
    for (int i = 0; i < D; i++) y[i] = x0[i] + 0.5 * m->h * k1[i];
    if (Y) memcpy(Y + D, y, sizeof(double) * D);
    f(m->model, y, k2);
    for (int i = 0; i < D; i++) y[i] = x0[i] + 0.5 * m->h * k2[i];
    if (Y) memcpy(Y + 2 * D, y, sizeof(double) * D);
    f(m->model, y, k3);
    for (int i = 0; i < D; i++) y[i] = x0[i] + m->h * k3[i];
    if (Y) memcpy(Y + 3 * D, y, sizeof(double) * D);
    f(m->model, y, k4);
    if (Y) memcpy(Y, x0, sizeof(double) * D);
    for (int i = 0; i < D; i++) {
        double n = 0.0;
        if (xi) n = m->noise_scale * (m->Fn[i * 3] * xi[0] + m->Fn[i * 3 + 1] * xi[1] + m->Fn[i * 3 + 2] * xi[2]);
        out[i] = x0[i] + m->h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) + n;
    }
}
/* Given g, the adjoint of the step's output, and the stored stages Y: the adjoint of its input state (gs, may be g).
   It is also the gradient in the perturbation, and is added to gdx. */
static void step_adjoint(const Model *m, const double *Y, const double *g, double *gs, double *gdx) {
    const int D = m->D; const double h = m->h;
    double gx[DMAX], gk1[DMAX], gk2[DMAX], gk3[DMAX], gk4[DMAX], t[DMAX];
    for (int i = 0; i < D; i++) { gx[i] = g[i]; gk1[i] = h / 6.0 * g[i]; gk2[i] = h / 3.0 * g[i]; gk3[i] = h / 3.0 * g[i]; gk4[i] = h / 6.0 * g[i]; }
    jt(m->model, Y + 3 * D, gk4, t); for (int i = 0; i < D; i++) { gx[i] += t[i]; gk3[i] += h * t[i]; }
    jt(m->model, Y + 2 * D, gk3, t); for (int i = 0; i < D; i++) { gx[i] += t[i]; gk2[i] += 0.5 * h * t[i]; }
    jt(m->model, Y + D, gk2, t);     for (int i = 0; i < D; i++) { gx[i] += t[i]; gk1[i] += 0.5 * h * t[i]; }
    jt(m->model, Y, gk1, t);         for (int i = 0; i < D; i++) gx[i] += t[i];
    for (int i = 0; i < D; i++) gdx[i] += gx[i];
    memcpy(gs, gx, sizeof(double) * D);
}
static double regime(const Model *m, const double *s) { return s[m->regime_index] * m->regime_scale; }
static int bad(double v) { return !isfinite(v) || fabs(v) >= BLOW_UP; }

/* ------------------------------------------------------------------ thread helper */
typedef void (*Work)(void *ctx, int first, int last, int thread);
typedef struct { Work w; void *ctx; int first, last, thread; } Slice;
static void *slice_run(void *p) { Slice *s = (Slice *)p; s->w(s->ctx, s->first, s->last, s->thread); return 0; }
static void parallel(Work w, void *ctx, int n, int threads) {
    if (threads < 1) threads = 1; if (threads > n) threads = n; if (threads > 64) threads = 64;
    if (threads == 1) { w(ctx, 0, n, 0); return; }
    pthread_t th[64]; Slice sl[64];
    for (int t = 0; t < threads; t++) {
        sl[t] = (Slice){w, ctx, (int)((long)n * t / threads), (int)((long)n * (t + 1) / threads), t};
        pthread_create(&th[t], 0, slice_run, &sl[t]);
    }
    for (int t = 0; t < threads; t++) pthread_join(th[t], 0);
}

/* ------------------------------------------------------------------ MPC: distance and gradient */
typedef struct {
    const Model *m; int H; const double *state, *plan, *noise; double *regime; int *blown;
    double *distance, *grad;         /* per thread: distance[thread], grad[thread * H * D] */
} Ens;
static void ens_gradient(void *p, int first, int last, int thread) {
    Ens *e = (Ens *)p; const Model *m = e->m; const int D = m->D, H = e->H;
    /* without a gradient (e->grad is NULL), the stages Y and states S are not stored and the adjoint is not run */
    double *Y = e->grad ? (double *)malloc(sizeof(double) * 4 * D * H) : 0;
    double *S = e->grad ? (double *)malloc(sizeof(double) * D * H) : 0;
    double *grad = e->grad ? e->grad + (long)thread * H * D : 0, dist = 0.0;
    for (int k = first; k < last; k++) {
        double s[DMAX]; memcpy(s, e->state, sizeof(double) * D); int b = 0;
        for (int t = 0; t < H; t++) {
            step(m, s, e->plan + (long)t * D, e->noise + ((long)k * H + t) * 3, s, Y ? Y + (long)t * 4 * D : 0);
            if (S) memcpy(S + (long)t * D, s, sizeof(double) * D);
            double u = regime(m, s); e->regime[(long)k * H + t] = u; b |= bad(u);
            if (u < m->threshold) dist += m->threshold - u;
        }
        e->blown[k] = b;
        if (!grad) continue;
        double g[DMAX]; memset(g, 0, sizeof g);
        for (int t = H - 1; t >= 0; t--) {
            if (regime(m, S + (long)t * D) < m->threshold) g[m->regime_index] -= m->regime_scale;
            step_adjoint(m, Y + (long)t * 4 * D, g, g, grad + (long)t * D);
        }
    }
    e->distance[thread] = dist; free(Y); free(S);
}
/* M forecasts of H steps from one state, all with the same perturbations plan (H, D) and each with its own noise
   (M, H, 3). Returns the mean over the forecasts of sum_t max(0, threshold - regime value). Out: grad (H, D), its
   gradient in the plan (NULL: not computed); regime_out (M, H); blown (M), 1 where a forecast blew up. */
double rc_distance_gradient(const Model *m, int M, int H, const double *state, const double *plan, const double *noise,
                            double *grad, double *regime_out, int *blown, int threads) {
    if (threads < 1) threads = 1; if (threads > M) threads = M; if (threads > 64) threads = 64;
    const long n = (long)H * m->D;
    double *dist = (double *)calloc(threads, sizeof(double)), *g = grad ? (double *)calloc(threads * n, sizeof(double)) : 0;
    Ens e = {m, H, state, plan, noise, regime_out, blown, dist, g};
    parallel(ens_gradient, &e, M, threads);
    double total = 0.0;
    if (grad) for (long i = 0; i < n; i++) { double v = 0.0; for (int t = 0; t < threads; t++) v += g[t * n + i]; grad[i] = v / M; }
    for (int t = 0; t < threads; t++) total += dist[t];
    free(dist); free(g); return total / M;
}

/* ------------------------------------------------------------------ RL: episodes of the policy */
/* n episodes of `steps` model steps. Every `interval` steps, episode r sets its perturbation from its own parameters
   theta_r (K, k + 1), where each cluster j has k direction values w_j and one gate value g_j:
       z = (s - mean) / std;   phi_j = softmax_j(-|z - mu_j|^2 / (2 width_j^2));
       where sum_j phi_j g_j > 0: dx = size * u / |u| * P^T with u = sum_j phi_j w_j; elsewhere: no perturbation.
   dx is added at the first step of the interval only. cost[r] = sum_t max(0, threshold - regime value) + perturbation_cost per
   perturbation; an episode that blows up stops and adds blow_up_cost. states (n, D) are updated in place;
   PT is P^T (k, D). */
typedef struct {
    const Model *m; int steps, interval, K, k; double *states; const double *xi, *mean, *std, *centres, *width, *theta, *PT;
    double size, perturbation_cost, blow_up_cost; double *cost;
} Episodes;
static void episodes_work(void *p, int first, int last, int thread) {
    Episodes *E = (Episodes *)p; const Model *m = E->m; const int D = m->D, K = E->K, k = E->k;
    double *phi = (double *)malloc(sizeof(double) * K);
    double z[DMAX], dx[DMAX], u[DMAX], zero[DMAX] = {0};
    for (int r = first; r < last; r++) {
        double *s = E->states + (long)r * D; const double *theta = E->theta + (long)r * K * (k + 1); double cost = 0.0;
        for (int t = 0; t < E->steps; t++) {
            if (t % E->interval == 0) {
                for (int i = 0; i < D; i++) z[i] = (s[i] - E->mean[i]) / E->std[i];
                double top = -INFINITY, total = 0.0;
                for (int j = 0; j < K; j++) {
                    const double *c = E->centres + (long)j * D; double d2 = 0.0;
                    for (int i = 0; i < D; i++) { double e = z[i] - c[i]; d2 += e * e; }
                    phi[j] = -d2 / (2.0 * E->width[j] * E->width[j]); if (phi[j] > top) top = phi[j];
                }
                for (int j = 0; j < K; j++) { phi[j] = exp(phi[j] - top); total += phi[j]; }
                for (int q = 0; q < k; q++) u[q] = 0.0;
                for (int j = 0; j < K; j++) { double w = phi[j] / total; for (int q = 0; q < k; q++) u[q] += w * theta[(long)j * (k + 1) + q]; }
                double gate = 0.0;
                for (int j = 0; j < K; j++) gate += theta[(long)j * (k + 1) + k] * phi[j] / total;
                if (gate <= 0.0) for (int q = 0; q < k; q++) u[q] = 0.0;
                double norm = 0.0; for (int q = 0; q < k; q++) norm += u[q] * u[q];
                if (norm > 0.0) cost += E->perturbation_cost;
                norm = sqrt(norm); for (int q = 0; q < k; q++) u[q] = norm > 0.0 ? E->size * u[q] / norm : 0.0;
                for (int i = 0; i < D; i++) { double v = 0.0; for (int q = 0; q < k; q++) v += u[q] * E->PT[(long)q * D + i]; dx[i] = v; }
            }
            step(m, s, t % E->interval ? zero : dx, E->xi ? E->xi + ((long)r * E->steps + t) * 3 : 0, s, 0);
            double v = regime(m, s);
            if (bad(v)) { cost += E->blow_up_cost; break; }
            if (v < m->threshold) cost += m->threshold - v;
        }
        E->cost[r] = cost;
    }
    free(phi);
}
void rc_episodes(const Model *m, int n, int steps, int interval, double *states, const double *xi, const double *mean,
                 const double *std, const double *centres, int K, const double *width, const double *theta, int k,
                 const double *PT, double size, double perturbation_cost, double blow_up_cost, double *cost, int threads) {
    Episodes E = {m, steps, interval, K, k, states, xi, mean, std, centres, width, theta, PT, size, perturbation_cost, blow_up_cost,
                  cost};
    parallel(episodes_work, &E, n, threads);
}

/* ------------------------------------------------------------------ one step, and long runs without control */
/* out (D): the state after one step; dx and xi may be NULL */
void rc_step(const Model *m, const double *s, const double *dx, const double *xi, double *out) { step(m, s, dx, xi, out, 0); }

/* n steps from s (updated in place) with noise xi (n, 3) or NULL. Out: the regime value after each step (n), and the
   state after every `stride` steps (n / stride, D) if stride > 0. */
void rc_run(const Model *m, double *s, long n, const double *xi, double *regime_out, int stride, double *states) {
    for (long k = 0; k < n; k++) {
        step(m, s, 0, xi ? xi + k * 3 : 0, s, 0);
        regime_out[k] = regime(m, s);
        if (stride > 0 && (k + 1) % stride == 0) memcpy(states + ((k + 1) / stride - 1) * m->D, s, sizeof(double) * m->D);
    }
}

/* n states (n, D), updated in place: `steps` steps each, with its own noise xi (n, steps, 3) */
typedef struct { const Model *m; int steps; double *states; const double *xi; } Forward;
static void forward_work(void *p, int first, int last, int thread) {
    Forward *E = (Forward *)p; const Model *m = E->m;
    for (int i = first; i < last; i++) {
        double *s = E->states + (long)i * m->D;
        for (int k = 0; k < E->steps; k++) step(m, s, 0, E->xi + ((long)i * E->steps + k) * 3, s, 0);
    }
}
void rc_forward(const Model *m, int n, int steps, double *states, const double *xi, int threads) {
    Forward E = {m, steps, states, xi};
    parallel(forward_work, &E, n, threads);
}
