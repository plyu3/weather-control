/* MPC's problem for GRAMPC v2.3 (Englert et al., 2019; source in grampc/), used by weather_control/mpc.py.

   One GRAMPC grid step is one model step, so N = H * interval model steps give Nhor = N + 1 grid points. The GRAMPC
   state holds the M forecasts one after another (M * D values). They share the control v (3 values, a = size * P v),
   which acts only at the first model step of each time step. Each forecast has its own fixed noise.
     J = (1/M) sum over the forecasts and the states 1, ..., N of max(0, threshold - regime value)
   State 0 is fixed and is not in J. GRAMPC's discrete adjoint takes the last state only from the terminal cost, so the
   last state is in V and not in l. Size limit: |v|^2 - 1 <= 0 (augmented Lagrangian), plus the box -1 <= v <= 1.
   The model step and its adjoint are those of weather_control/csrc/rc_core.c, included here without changes. */
#include "grampc.h"
#include "rc_core.c"

typedef struct {
    const Model *m;
    int M, N, interval;
    const double *noise, *A; /* noise (M, N, 3); A = size * P (D, 3) */
    double *G;               /* (N, D): the adjoint of the perturbation at each model step, saved by dfdx_vec */
    long forward, adjoint;   /* model steps of all forecasts, forward and adjoint */
} Problem;
#define PB ((Problem *)userparam)

void ocp_dim(typeInt *Nx, typeInt *Nu, typeInt *Np, typeInt *Ng, typeInt *Nh, typeInt *NgT, typeInt *NhT,
             typeUSERPARAM *userparam) {
    *Nx = PB->M * PB->m->D; *Nu = 3; *Np = 0; *Ng = 0; *Nh = 1; *NgT = 0; *NhT = 0;
}
static int perturb(const Problem *q, int k, const double *v, double *dx) {
    if (k % q->interval) return 0;
    for (int i = 0; i < q->m->D; i++) dx[i] = q->A[3 * i] * v[0] + q->A[3 * i + 1] * v[1] + q->A[3 * i + 2] * v[2];
    return 1;
}
void ffct(typeRNum *out, ctypeRNum t, ctypeRNum *x, ctypeRNum *u, ctypeRNum *p, const typeGRAMPCparam *param,
          typeUSERPARAM *userparam) {
    const int D = PB->m->D, k = (int)lround(t); double dx[DMAX]; const int on = perturb(PB, k, u, dx);
    for (int j = 0; j < PB->M; j++)
        step(PB->m, x + j * D, on ? dx : 0, PB->noise + ((long)j * PB->N + k) * 3, out + j * D, 0);
    PB->forward += PB->M;
}
void dfdx_vec(typeRNum *out, ctypeRNum t, ctypeRNum *x, ctypeRNum *u, ctypeRNum *p, ctypeRNum *vec,
              const typeGRAMPCparam *param, typeUSERPARAM *userparam) {
    const int D = PB->m->D, k = (int)lround(t); double dx[DMAX], Y[4 * DMAX], next[DMAX];
    const int on = perturb(PB, k, u, dx); double *G = PB->G + (long)k * D;
    memset(G, 0, sizeof(double) * D);
    for (int j = 0; j < PB->M; j++) {
        step(PB->m, x + j * D, on ? dx : 0, PB->noise + ((long)j * PB->N + k) * 3, next, Y); /* the RK4 stages again */
        step_adjoint(PB->m, Y, vec + j * D, out + j * D, G);
    }
    PB->adjoint += PB->M;
}
/* GRAMPC calls this after the adjoint run, with the same x, u and adjoint as dfdx_vec, so G holds (df/ddx)^T vec. */
void dfdu_vec(typeRNum *out, ctypeRNum t, ctypeRNum *x, ctypeRNum *u, ctypeRNum *p, ctypeRNum *vec,
              const typeGRAMPCparam *param, typeUSERPARAM *userparam) {
    const int D = PB->m->D, k = (int)lround(t); const double *G = PB->G + (long)k * D;
    for (int q = 0; q < 3; q++) out[q] = 0;
    if (k % PB->interval == 0)
        for (int i = 0; i < D; i++) for (int q = 0; q < 3; q++) out[q] += PB->A[3 * i + q] * G[i];
}
static double distance(const Problem *q, const double *x, double *grad) {
    double d = 0.0; const Model *m = q->m;
    for (int j = 0; j < q->M; j++) {
        const double r = regime(m, x + j * m->D);
        if (r < m->threshold) {
            d += (m->threshold - r) / q->M;
            if (grad) grad[j * m->D + m->regime_index] = -m->regime_scale / q->M;
        }
    }
    return d;
}
void lfct(typeRNum *out, ctypeRNum t, ctypeRNum *x, ctypeRNum *u, ctypeRNum *p, const typeGRAMPCparam *param,
          typeUSERPARAM *userparam) {
    const int k = (int)lround(t);
    out[0] = (k > 0 && k < PB->N) ? distance(PB, x, 0) : 0.0;
}
void dldx(typeRNum *out, ctypeRNum t, ctypeRNum *x, ctypeRNum *u, ctypeRNum *p, const typeGRAMPCparam *param,
          typeUSERPARAM *userparam) {
    const int k = (int)lround(t);
    memset(out, 0, sizeof(double) * param->Nx);
    if (k > 0 && k < PB->N) distance(PB, x, out);
}
void Vfct(typeRNum *out, ctypeRNum T, ctypeRNum *x, ctypeRNum *p, const typeGRAMPCparam *param,
          typeUSERPARAM *userparam) {
    out[0] = distance(PB, x, 0);
}
void dVdx(typeRNum *out, ctypeRNum T, ctypeRNum *x, ctypeRNum *p, const typeGRAMPCparam *param,
          typeUSERPARAM *userparam) {
    memset(out, 0, sizeof(double) * param->Nx);
    distance(PB, x, out);
}
void hfct(typeRNum *out, ctypeRNum t, ctypeRNum *x, ctypeRNum *u, ctypeRNum *p, const typeGRAMPCparam *param,
          typeUSERPARAM *userparam) {
    out[0] = u[0] * u[0] + u[1] * u[1] + u[2] * u[2] - 1.0;
}
void dhdu_vec(typeRNum *out, ctypeRNum t, ctypeRNum *x, ctypeRNum *u, ctypeRNum *p, ctypeRNum *vec,
              const typeGRAMPCparam *param, typeUSERPARAM *userparam) {
    for (int q = 0; q < 3; q++) out[q] = 2.0 * u[q] * vec[0];
}
/* not used by this problem */
#define XUP typeRNum *out, ctypeRNum t, ctypeRNum *x, ctypeRNum *u, ctypeRNum *p
#define END const typeGRAMPCparam *param, typeUSERPARAM *userparam
#define TXP typeRNum *out, ctypeRNum T, ctypeRNum *x, ctypeRNum *p
void dfdp_vec(XUP, ctypeRNum *vec, END) {}
void dldu(XUP, END) {}
void dldp(XUP, END) {}
void dVdp(TXP, END) {}
void dVdT(TXP, END) {}
void gfct(XUP, END) {}
void dgdx_vec(XUP, ctypeRNum *vec, END) {}
void dgdu_vec(XUP, ctypeRNum *vec, END) {}
void dgdp_vec(XUP, ctypeRNum *vec, END) {}
void dhdx_vec(XUP, ctypeRNum *vec, END) {}
void dhdp_vec(XUP, ctypeRNum *vec, END) {}
void gTfct(TXP, END) {}
void dgTdx_vec(TXP, ctypeRNum *vec, END) {}
void dgTdp_vec(TXP, ctypeRNum *vec, END) {}
void dgTdT_vec(TXP, ctypeRNum *vec, END) {}
void hTfct(TXP, END) {}
void dhTdx_vec(TXP, ctypeRNum *vec, END) {}
void dhTdp_vec(TXP, ctypeRNum *vec, END) {}
void dhTdT_vec(TXP, ctypeRNum *vec, END) {}
void dfdx(XUP, END) {}
void dfdxtrans(XUP, END) {}
void dfdt(XUP, END) {}
void dHdxdt(XUP, ctypeRNum *vec, END) {}
void Mfct(typeRNum *out, END) {}
void Mtrans(typeRNum *out, END) {}

/* Solve one problem with GRAMPC. V0 (H, 3): the starting plan. Out: V (H, 3); grad (H, 3), GRAMPC's gradient at the
   last gradient iteration; info = J, J with constraint terms, gradient iterations, multiplier iterations, forward and
   adjoint model steps, status and GRAMPC's constraint norm. */
void solve(const Model *m, int M, int H, int interval, const double *state, const double *noise, const double *A,
           const double *V0, const char *line_search, int max_grad, int max_mult, double grad_tol, double pen_min,
           double ls_max, double *V, double *grad, double *info) {
    const int N = H * interval, D = m->D, Nx = M * D;
    Problem q = {m, M, N, interval, noise, A, (double *)calloc((long)N * D, sizeof(double)), 0, 0};
    typeGRAMPC *g;
    grampc_init(&g, &q);
    double *x0 = (double *)malloc(sizeof(double) * Nx), u0[3] = {0, 0, 0}, lo[3] = {-1, -1, -1}, hi[3] = {1, 1, 1};
    for (int j = 0; j < M; j++) memcpy(x0 + j * D, state, sizeof(double) * D);
    grampc_setopt_int(g, "Nhor", N + 1);
    grampc_setopt_int(g, "MaxGradIter", max_grad);
    grampc_setopt_int(g, "MaxMultIter", max_mult);
    grampc_setopt_string(g, "Integrator", "discrete");
    grampc_setopt_string(g, "IntegratorCost", "discrete");
    grampc_setopt_string(g, "LineSearchType", line_search);
    grampc_setopt_string(g, "ShiftControl", "off");
    grampc_setopt_string(g, "ConvergenceCheck", "on");
    grampc_setopt_real(g, "ConvergenceGradientRelTol", grad_tol);
    if (pen_min > 0) grampc_setopt_real(g, "PenaltyMin", pen_min);
    if (ls_max > 0) grampc_setopt_real(g, "LineSearchMax", ls_max);
    grampc_setparam_real_vector(g, "x0", x0);
    grampc_setparam_real_vector(g, "u0", u0);
    grampc_setparam_real_vector(g, "umin", lo);
    grampc_setparam_real_vector(g, "umax", hi);
    grampc_setparam_real(g, "dt", 1.0);
    grampc_setparam_real(g, "Thor", (double)N);
    int solved = 0;
    if (pen_min < 0) {
        /* GRAMPC's estimate of PenaltyMin, as grampc_estim_penmin(g, 1): a trial run from the zero plan (u0), then the
           estimate from its J and constraints. grampc_estim_penmin exits the program when that J is zero, because the
           estimate is then zero. A zero J cannot be improved, so that plan is kept. Model steps of the trial count. */
        grampc_run(g);
        if (g->sol->J[0] > 0) grampc_estim_penmin(g, 0);
        else solved = 1;
    }
    if (!solved) {
        for (int i = 0; i < H; i++)
            for (int c = 0; c < 3; c++)
                g->rws->u[3L * i * interval + c] = g->rws->uprev[3L * i * interval + c] = V0[3 * i + c];
        grampc_run(g);
    }
    for (int i = 0; i < H; i++)
        for (int c = 0; c < 3; c++) {
            V[3 * i + c] = g->rws->u[3L * i * interval + c];
            grad[3 * i + c] = g->rws->gradu[3L * i * interval + c];
        }
    int iterations = 0, outer = 0;
    for (int i = 0; i < max_mult; i++) { iterations += g->sol->iter[i]; outer += g->sol->iter[i] > 0; }
    info[0] = g->sol->J[0]; info[1] = g->sol->J[1]; info[2] = iterations; info[3] = outer;
    info[4] = (double)q.forward; info[5] = (double)q.adjoint; info[6] = g->sol->status; info[7] = g->sol->cfct;
    grampc_free(&g); free(x0); free(q.G);
}
