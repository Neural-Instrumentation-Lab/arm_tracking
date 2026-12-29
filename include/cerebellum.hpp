#pragma once
// Direct port of garrido_brain_v01.py:cerebellum (plus BrainError, the
// per-population neuron parameter tables, and restrictAngle).
//
// This is a recreation of the cerebellar control described in:
// "On Robot Compliance: A Cerebellar Control Approach" -- Abadia, Naveros,
// Garrido, Ros, Luque.

#include <vector>
#include <array>
#include <cstdint>
#include <cstddef>
#include <stdexcept>
#include <algorithm>
#include <cmath>

#include "neuron_params.hpp"
#include "lif_neuron.hpp"
#include "subcomplexes.hpp"
#include "arm_assets.hpp"

class BrainError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Neuron parameters from Table 2.
inline const NeuronParams GC_params{
    /*Cm=*/2.0e-12, /*gL=*/1.0e-9, /*EL=*/-65e-3, /*E_AMPA=*/0.0, /*E_GABA=*/-80e-3,
    /*V_thr=*/-50.0e-3, /*T_ref=*/1.0e-3, /*tau_AMPA=*/1.0e-3, /*tau_NMDA=*/20e-3, /*tau_GABA=*/5.0e-3
};
inline const NeuronParams PC_params{
    /*Cm=*/100.0e-12, /*gL=*/6.0e-9, /*EL=*/-70e-3, /*E_AMPA=*/0.0, /*E_GABA=*/-80e-3,
    /*V_thr=*/-52.0e-3, /*T_ref=*/2.0e-3, /*tau_AMPA=*/1.2e-3, /*tau_NMDA=*/20e-3, /*tau_GABA=*/5.0e-3
};
inline const NeuronParams DCN_params{
    /*Cm=*/2.0e-12, /*gL=*/0.2e-9, /*EL=*/-70e-3, /*E_AMPA=*/0.0, /*E_GABA=*/-80.0e-3,
    /*V_thr=*/-40.0e-3, /*T_ref=*/1.0e-3, /*tau_AMPA=*/0.5e-3, /*tau_NMDA=*/14.0e-3, /*tau_GABA=*/10.0e-3
};

class cerebellum {
public:
    // --- class-level constants (cerebellum.ALPHA / .BETA / ... in Python) ---
    static constexpr double ALPHA = 0.002e-9;          // (S)
    static constexpr double BETA = -0.001e-9;          // (S)
    static constexpr double INIT_PF_PC_WT = 1.6e-9;    // (S)
    static constexpr double W_MIN = 0.0;               // pf-pc weight lims (S)
    static constexpr double W_MAX = 5e-9;

    // --- DCN plasticity, Luque et al. 2016 (reading/luque_2016.pdf), Eqs. 5-8 ---
    // The paper gives the rules but no values. Each rule is set by the rate it settles at, chosen
    // near this model's untrained rates (PC ~47 Hz, DCN ~190 Hz with sub-steps) so plasticity starts near rest.
    // PCs and DCNs run SUBSTEPS sub-steps per 2 ms tick so the 5 ms kernels see real spike timing
    // (on the 2 ms grid, regular DCN firing aliased against the kernel's cos^2 lobes).
    // MF-DCN (Eqs. 5-6): LTP = fixed MF_DCN_ALPHA per MF spike; LTD = mf_dcn_beta * k(t_MF - t_PC)
    // for every MF spike before or after a PC spike reaching that DCN.
    // Balance: alpha = beta * r_PC * integral(k)  ->  PCs above MF_DCN_PC_RATE depress, below potentiate.
    static constexpr double MF_DCN_ALPHA = 3e-15;      // (S) per MF spike
    static constexpr double MF_DCN_PC_RATE = 45.0;     // (Hz) PC rate where MF-DCN LTP and LTD balance (sets mf_dcn_beta)
    static constexpr double MF_DCN_TAU = 5e-3;         // (s) kernel tau, EDLUT SimetricCosAdditiveKernel
    static constexpr double MF_DCN_EXPONENT = 1.0;     // kernel decay exp(-exponent*t/tau), EDLUT
    // weight caps: per-synapse peak conductances of Luque 2016 Table A1 (DCN excitatory 1 nS,
    // inhibitory 30 nS); EDLUT bounds a plastic synapse's weight by its peak conductance
    static constexpr double MF_DCN_W_MIN = 0.0;        // (S) per MF-DCN synapse
    static constexpr double MF_DCN_W_MAX = 1e-9;       // Table A1
    // PC-DCN symmetric i-STDP (Eq. 8): every PC spike depresses by PC_DCN_LTD_MAX; every PC/DCN
    // spike pair potentiates by pc_dcn_ltp_max * k(t_DCN - t_PC). Balance: the DCN settles at
    // PC_DCN_DCN_RATE = LTD_MAX / (LTP_MAX * integral(k)) (sets pc_dcn_ltp_max).
    static constexpr double PC_DCN_LTD_MAX = 3.5e-13;  // (S) per PC spike
    static constexpr double PC_DCN_DCN_RATE = 190.0;   // (Hz) DCN rate where PC-DCN LTP and LTD balance (untrained rate with sub-steps)
    // fraction of random-timing PC/DCN pairs the kernel catches in the closed loop (PC spikes shape
    // DCN spike timing); measured in the untrained loop, see README
    static constexpr double PC_DCN_PAIR_FACTOR = 0.96;
    static constexpr double PC_DCN_TAU = 5e-3;         // (s) kernel tau, EDLUT SimetricCosSTDPAdditiveKernel
    static constexpr double PC_DCN_EXPONENT = 1.0;     // kernel decay, EDLUT
    static constexpr double PC_DCN_W_MIN = 0.0;        // (S) per PC-DCN synapse
    static constexpr double PC_DCN_W_MAX = 30e-9;      // Table A1
    static constexpr int SUBSTEPS = 8;                 // PC/DCN sub-steps per tick (0.25 ms)

    // Signature order matches the Python constructor exactly:
    // __init__(self, qMins, qdMins, qMaxs, qdMaxs, n_dof=6, qdCurMins=None, qdCurMaxs=None)
    // qdMins/qdMaxs encode the desired velocity; qdCurMins/qdCurMaxs encode the
    // measured velocity (EDLUT_BAXTER gives the two RBF banks separate ranges).
    // Left empty, the measured velocity uses the desired velocity's range.
    cerebellum(std::vector<double> qMins, std::vector<double> qdMins,
               std::vector<double> qMaxs, std::vector<double> qdMaxs,
               std::size_t n_dof = 6,
               std::vector<double> qdCurMins = {}, std::vector<double> qdCurMaxs = {})
        : nJoints(n_dof),
          t(0),
          qmins(std::move(qMins)), qdmins(std::move(qdMins)),
          qmaxs(std::move(qMaxs)), qdmaxs(std::move(qdMaxs)),
          qdcurmins(qdCurMins.empty() ? qdmins : std::move(qdCurMins)),
          qdcurmaxs(qdCurMaxs.empty() ? qdmaxs : std::move(qdCurMaxs)),
          gcNeurons(nGC * n_dof, GC_params),
          gc_ampa_input(nGC * n_dof, 0.0),
          cf_output(nCF * n_dof, 0),
          n_pc_total(nPC * n_dof),
          pf_pc_wts(static_cast<std::size_t>(nGC * n_dof) * (nPC * n_dof), INIT_PF_PC_WT),
          pc_out(nPC * n_dof, 0),
          pcNeurons(nPC * n_dof, PC_params),
          dcnNeurons(nDCN * n_dof, DCN_params),
          prevDCN(15 * n_dof, 0.0),
          pfs(nGC * n_dof, 0),
          nMF_active(nMF_subgroups * n_dof),
          n_dcn_total(nDCN * n_dof),
          mf_dcn_wts(static_cast<std::size_t>(nMF * n_dof) * (nDCN * n_dof),
                     W_MF_DCN / static_cast<double>(nMF_subgroups * n_dof)),
          mf_idx(nMF_subgroups * n_dof, 0),
          pc_dcn_wts(nPC * n_dof, W_PC_DCN) {
        // The Python source hardcodes TORQUE_ALPHA and the climbing-fiber
        // kp/kd gains as length-6 lists -- i.e. it implicitly assumes
        // n_dof == 6 (a 6-DOF arm). Rather than silently reading out of
        // bounds (undefined behavior in C++, unlike numpy's broadcasting
        // error), we check that assumption explicitly here.
        if (nJoints != 6) {
            throw BrainError(
                "cerebellum: n_dof must be 6 -- the original model hardcodes "
                "TORQUE_ALPHA and the climbing-fiber kp/kd gains for a 6-DOF arm.");
        }
        if (qmins.size() != nJoints || qmaxs.size() != nJoints ||
            qdmins.size() != nJoints || qdmaxs.size() != nJoints ||
            qdcurmins.size() != nJoints || qdcurmaxs.size() != nJoints) {
            throw BrainError("cerebellum: qMins/qdMins/qMaxs/qdMaxs/qdCurMins/qdCurMaxs must each have n_dof elements.");
        }

        for (std::size_t j = 0; j < nJoints; ++j) {
            MF_complexesQ.emplace_back(qmins[j], qmaxs[j], nMF_per_subgroup);
            MF_complexesQdes.emplace_back(qmins[j], qmaxs[j], nMF_per_subgroup);
            MF_complexesQd.emplace_back(qdcurmins[j], qdcurmaxs[j], nMF_per_subgroup);
            MF_complexesQddes.emplace_back(qdmins[j], qdmaxs[j], nMF_per_subgroup);
        }
        mf_out.assign(nMF * nJoints, 0.0);

        for (std::size_t j = 0; j < nJoints * 2; ++j)
            CF_complexes.emplace_back(static_cast<int>(nCF / 2));

        kernelLookup = makeKernelLookup();

        // DCN STDP: exact kernel traces stepped every sub-step
        mf_dcn_beta = MF_DCN_ALPHA / (MF_DCN_PC_RATE * dcn_kernel_integral(MF_DCN_TAU, MF_DCN_EXPONENT));
        pc_dcn_ltp_max = PC_DCN_LTD_MAX / (PC_DCN_DCN_RATE * dcn_kernel_integral(PC_DCN_TAU, PC_DCN_EXPONENT)
                                           * PC_DCN_PAIR_FACTOR);
        mf_trace = SymCosTrace(nMF * nJoints, MF_DCN_TAU, MF_DCN_EXPONENT, subStep);
        pc_trace_mf = SymCosTrace(n_pc_total, MF_DCN_TAU, MF_DCN_EXPONENT, subStep);
        pc_trace = SymCosTrace(n_pc_total, PC_DCN_TAU, PC_DCN_EXPONENT, subStep);
        dcn_trace = SymCosTrace(n_pc_total, PC_DCN_TAU, PC_DCN_EXPONENT, subStep);
        pc_sub.assign(static_cast<std::size_t>(SUBSTEPS) * n_pc_total, 0);
        dcn_sub.assign(static_cast<std::size_t>(SUBSTEPS) * n_dcn_total, 0);
        dcnOut.assign(n_dcn_total, 0);
    }

    // Turn learning on/off per synaptic site (Experiment.plastic). Frozen sites keep their weights.
    void setActiveSites(bool pf_pc = true, bool mf_dcn = true, bool pc_dcn = true) {
        plastic_pf_pc = pf_pc;
        plastic_mf_dcn = mf_dcn;
        plastic_pc_dcn = pc_dcn;
    }

    // ---- per-instance "constants" set in __init__ ----
    std::size_t nJoints;
    int64_t t;  // step counter (matches Python's int self.t, incremented by 1 per compute() call)

    static constexpr int nMF_subgroups = 4;
    static constexpr int nMF_per_subgroup = 10;
    static constexpr int nMF = nMF_per_subgroup * nMF_subgroups;

    static constexpr double W_MF_GC = 0.18e-9;
    static constexpr double W_PC_DCN = 1e-9;
    static constexpr double W_MF_DCN = 2.4e-9;
    static constexpr double W_CF_DCN_AMPA = 0.5e-9;
    static constexpr double W_CF_DCN_NMDA = 0.25e-9;

    // TORQUE_ALPHA is a per-instance list in Python; here it's a fixed
    // 6-element array (n_dof is required to be 6 -- see constructor).
    // The paper's alpha_j (EDLUT_BAXTER spike_decoder delta_spike_list). s1's gravity load is
    // reduced by the counterbalance spring modelled in arm_assets_v02.baxter_reduced.
    static constexpr std::array<double, 6> TORQUE_ALPHA = {0.75, 1.0, 0.375, 0.5, 0.05, 0.05};

    static constexpr std::size_t nGC = 10000;   // nMF_per_subgroup ** nMF_subgroups
    static constexpr std::size_t nCF = 100;
    static constexpr std::size_t nPC = 100;
    static constexpr std::size_t nDCN = 100;

    std::vector<double> qmins, qdmins, qmaxs, qdmaxs;
    std::vector<double> qdcurmins, qdcurmaxs;  // measured-velocity MF range

    static constexpr double effDelay = 50e-3;  // unused downstream, kept for parity
    static constexpr double affDelay = 50e-3;

    LIFPopulation gcNeurons;
    std::vector<double> gc_ampa_input;
    PFSpikeHistory pf_history;

    std::vector<CFsubcomplexALT> CF_complexes;
    std::vector<uint8_t> cf_output;

    std::vector<MFsubcomplex> MF_complexesQ, MF_complexesQdes, MF_complexesQd, MF_complexesQddes;
    std::vector<double> mf_out;

    std::size_t n_pc_total;
    std::vector<double> pf_pc_wts;  // flat, row-major: [nGC*nJoints x n_pc_total]
    std::vector<uint8_t> pc_out;  // PC spikes this tick (count over sub-steps)
    std::vector<uint8_t> dcnOut;  // DCN spikes this tick (torque + raster plot)

    LIFPopulation pcNeurons;
    LIFPopulation dcnNeurons;

    std::vector<double> prevDCN;  // flat, row-major: [15 x nJoints]

    static constexpr double timeStep = 2e-3;
    static constexpr double subStep = timeStep / SUBSTEPS;

    std::array<double, 201> kernelLookup{};  // kernelLookup[k] == python's kernelLookup[-k], k in [0,200]

    std::vector<uint8_t> pfs;  // last granular-layer output (self.pfs in Python)

    // which synaptic sites learn (see setActiveSites)
    bool plastic_pf_pc = true;
    bool plastic_mf_dcn = true;
    bool plastic_pc_dcn = true;

    // MF -> DCN: every MF reaches every DCN (Luque 2016). Every tick exactly one MF per subgroup
    // per joint fires (the one-hot state code that also drives the GCs), so each DCN gets
    // nMF_active MF spikes a tick; starting each synapse at W_MF_DCN / nMF_active gives every
    // DCN the same W_MF_DCN per tick as the old fixed MF drive.
    std::size_t nMF_active;
    std::size_t n_dcn_total;
    std::vector<double> mf_dcn_wts;  // flat, row-major: [nMF*nJoints x n_dcn_total]
    std::vector<int64_t> mf_idx;     // MFs that fired this tick (nMF_active of them)
    // PC -> DCN: one-to-one (PC i inhibits DCN i)
    std::vector<double> pc_dcn_wts;

    // DCN STDP amplitudes and kernel traces (stepped every sub-step)
    double mf_dcn_beta = 0.0, pc_dcn_ltp_max = 0.0;
    SymCosTrace mf_trace;      // MF spikes, per MF (MF-DCN)
    SymCosTrace pc_trace_mf;   // PC spikes, per DCN (MF-DCN)
    SymCosTrace pc_trace;      // PC spikes, per synapse (PC-DCN)
    SymCosTrace dcn_trace;     // DCN spikes, per synapse (PC-DCN)
    // spikes of each sub-step of the last tick, row-major [SUBSTEPS x n]
    std::vector<uint8_t> pc_sub, dcn_sub;

    std::array<double, 201> makeKernelLookup() const {
        std::array<double, 201> table{};
        for (int k = 0; k <= 200; ++k) {
            const double x = static_cast<double>(-k);
            table[k] = ltd_kernel(x * timeStep);
        }
        return table;
    }

    // x is expected to be an exact integer number of timesteps <= 0 (a
    // difference of two step counters), matching the Python dict lookup
    // self.kernelLookup[x_val] for x_val in {0, -1, ..., -200}.
    double kernelLookupAt(double x) const {
        long k = std::lround(-x);
        if (k < 0) k = 0;
        if (k > 200) k = 200;  // shouldn't happen given the 200-step prune window
        return kernelLookup[static_cast<std::size_t>(k)];
    }

    // Convert (q, qd, q_des, qd_des) into 4 digits in [0, 9], one per MF
    // subgroup. As in EDLUT_BAXTER's ROSRBFBank_delay: 10 centers spaced
    // (hi-lo)/9 apart from lo to hi, the value is clamped to [lo, hi], and the
    // MF whose center is nearest fires (so the two end bins are half-width).
    std::array<int, 4> encode_mf_address(const std::array<double, 4>& state,
                                          const std::array<std::pair<double, double>, 4>& value_ranges) const {
        std::array<int, 4> digits{};
        for (int i = 0; i < 4; ++i) {
            const double lo = value_ranges[i].first;
            const double hi = value_ranges[i].second;
            const double value = std::clamp(state[i], lo, hi);
            const double center_step = (hi - lo) / (nMF_per_subgroup - 1);
            int digit = static_cast<int>(std::floor((value - lo) / center_step + 0.5));
            digit = std::clamp(digit, 0, nMF_per_subgroup - 1);
            digits[i] = digit;
        }
        return digits;
    }

    // Combine 4 base-10 digits into a single GC index in [0, 9999], offset
    // into this joint's block of the flat GC population.
    int64_t address_to_gc_index(const std::array<int, 4>& digits, std::size_t nJoint) const {
        const int d0 = digits[0], d1 = digits[1], d2 = digits[2], d3 = digits[3];
        return (d0 + d1 * nMF_per_subgroup
                   + d2 * nMF_per_subgroup * nMF_per_subgroup
                   + d3 * nMF_per_subgroup * nMF_per_subgroup * nMF_per_subgroup)
               + static_cast<int64_t>(nJoint) * static_cast<int64_t>(nGC);
    }

    // "ONE-HOT IMPLEMENTATION" -- the RBF-based MF path in the Python
    // source is commented out ("NOT WORKING YET") and is not ported here.
    void granularLayer(const std::vector<double>& q, const std::vector<double>& qd,
                        const std::vector<double>& qdes, const std::vector<double>& qddes,
                        double dt) {
        // only one GC per joint gets input each tick, so clear just last tick's instead of all 60000
        for (std::size_t idx : gc_driven_) gc_ampa_input[idx] = 0.0;
        gc_driven_.clear();

        for (std::size_t j = 0; j < nJoints; ++j) {
            std::array<double, 4> state{q[j], qd[j], qdes[j], qddes[j]};
            std::array<std::pair<double, double>, 4> ranges{{
                {qmins[j], qmaxs[j]},
                {qdcurmins[j], qdcurmaxs[j]},
                {qmins[j], qmaxs[j]},
                {qdmins[j], qdmaxs[j]},
            }};
            const auto digits = encode_mf_address(state, ranges);
            const int64_t addressed_index = address_to_gc_index(digits, j);
            gc_ampa_input[static_cast<std::size_t>(addressed_index)] = W_MF_GC * nMF_subgroups;
            gc_driven_.push_back(static_cast<std::size_t>(addressed_index));
            // the MFs behind this GC: MF index = joint*nMF + subgroup*nMF_per_subgroup + digit
            for (int sg = 0; sg < nMF_subgroups; ++sg)
                mf_idx[j * nMF_subgroups + sg] = static_cast<int64_t>(j * nMF + sg * nMF_per_subgroup + digits[sg]);
        }

        pfs = gcNeurons.step(dt, gc_ampa_input.data());
    }

    static double errorCalc(double error) {
        const double max_error = 1.0;
        return 0.2 + 0.8 * (1.0 - std::exp(-error * 90.0 / max_error));
    }

    void climbingFibers(const std::vector<double>& qErr, const std::vector<double>& qdErr, double dt) {
        std::fill(cf_output.begin(), cf_output.end(), 0);

        static constexpr std::array<double, 6> kp = {1.5, 2, 3, 2, 3, 3};
        static constexpr std::array<double, 6> kd = {1.5, 1, 3, 1, 3, 0.5};

        for (std::size_t j = 0; j < nJoints; ++j) {
            const double sigError = kp[j] * qErr[j] + kd[j] * qdErr[j];
            // positive error -> agonist microzone (DCN half that pushes +).
            // Only the error's side may start new bursts this tick (as in
            // EDLUT_BAXTER: error > 0 -> positive generator, else negative
            // generator with -error); the other side only finishes bursts in flight.
            const bool positive = sigError > 0.0;
            const std::size_t startIdx = j * nCF;
            const std::size_t half = nCF / 2;

            auto spiked_agon = CF_complexes[j * 2].step(dt, positive ? sigError : 0.0, positive);
            auto spiked_antagon = CF_complexes[j * 2 + 1].step(dt, positive ? 0.0 : -sigError, !positive);
            std::copy(spiked_agon.begin(), spiked_agon.end(), cf_output.begin() + startIdx);
            std::copy(spiked_antagon.begin(), spiked_antagon.end(), cf_output.begin() + startIdx + half);
        }
    }

    // Advance PF-PC weights by one timestep's worth of LTP + LTD.
    // pf_spike_idx: flat GC/PF indices that fired THIS timestep.
    // cf_spike_idx: flat CF indices that fired THIS timestep -- assumed to
    //   equal the PC column index each maps to (one-to-one CF-PC
    //   connectivity per Table I).
    void update_pf_pc_weights(const std::vector<int64_t>& pf_spike_idx,
                               const std::vector<int64_t>& cf_spike_idx,
                               double current_t) {
        // --- LTP: fixed jump of ALPHA at every PF spike, applied to ALL PC
        //     columns (every PF connects to every PC). No dt factor -- this
        //     is a discrete per-spike jump, not a rate. ---
        //
        // NOTE: Python does `pf_pc_wts[pf_spike_idx, :] += ALPHA` via numpy
        // fancy indexing. If pf_spike_idx contained a duplicate row, numpy's
        // buffered `a[idx] += x` applies the addition only ONCE per row
        // regardless of how many times it appears (unlike np.add.at, which
        // *would* accumulate once per occurrence). In real use pf_spike_idx
        // always comes from np.nonzero(...), so it's already duplicate-free
        // -- but we dedupe defensively here to match numpy's semantics
        // exactly even if this method is ever called with duplicates.
        if (!pf_spike_idx.empty()) {
            std::vector<int64_t> unique_rows(pf_spike_idx.begin(), pf_spike_idx.end());
            std::sort(unique_rows.begin(), unique_rows.end());
            unique_rows.erase(std::unique(unique_rows.begin(), unique_rows.end()), unique_rows.end());
            for (int64_t row : unique_rows) {
                double* row_ptr = &pf_pc_wts[static_cast<std::size_t>(row) * n_pc_total];
                for (std::size_t c = 0; c < n_pc_total; ++c)
                    row_ptr[c] = std::clamp(row_ptr[c] + ALPHA, W_MIN, W_MAX);
            }
        }

        // --- Record this step's PF spikes for future LTD lookups, then
        //     prune anything old enough to be kernel-negligible. ---
        pf_history.record(pf_spike_idx, current_t);
        pf_history.prune(current_t);

        // --- LTD: every CF spike this step looks back at PF history and
        //     applies a kernel-weighted decrement, restricted to that CF's
        //     own PC column. ---
        if (!cf_spike_idx.empty()) {
            std::vector<int64_t>& hist_idx = hist_idx_;
            std::vector<double>& hist_time = hist_time_;
            pf_history.flatten(hist_idx, hist_time);
            if (!hist_idx.empty()) {
                // rows to clamp afterwards, each once (a GC that keeps firing appears many times in
                // the history). Marked in a flag per row instead of a std::set; rows are independent,
                // so clamping them in a different order gives the same weights.
                std::vector<int64_t>& touched_rows = touched_rows_;
                touched_rows.clear();
                row_touched_.resize(pf_pc_wts.size() / n_pc_total, 0);
                for (std::size_t i = 0; i < hist_idx.size(); ++i) {
                    const double x = hist_time[i] - current_t;
                    const double k = kernelLookupAt(x);
                    if (k != 0.0) {
                        const int64_t row = hist_idx[i];
                        if (!row_touched_[static_cast<std::size_t>(row)]) {
                            row_touched_[static_cast<std::size_t>(row)] = 1;
                            touched_rows.push_back(row);
                        }
                        const double v = BETA * k;
                        double* row_ptr = &pf_pc_wts[static_cast<std::size_t>(row) * n_pc_total];
                        for (int64_t col : cf_spike_idx) row_ptr[col] += v;
                    }
                }
                for (int64_t row : touched_rows) {
                    row_touched_[static_cast<std::size_t>(row)] = 0;
                    double* row_ptr = &pf_pc_wts[static_cast<std::size_t>(row) * n_pc_total];
                    for (int64_t col : cf_spike_idx) row_ptr[col] = std::clamp(row_ptr[col], W_MIN, W_MAX);
                }
            }
        }
    }

    // PF-PC learning for this tick, then the PF drive onto the PCs (pc_ampa_inp_)
    void PCinput() {
        std::vector<int64_t>& pf_idx = pf_idx_;
        std::vector<int64_t>& cf_idx = cf_idx_;
        pf_idx.clear();
        cf_idx.clear();
        for (std::size_t i = 0; i < pfs.size(); ++i)
            if (pfs[i]) pf_idx.push_back(static_cast<int64_t>(i));
        for (std::size_t i = 0; i < cf_output.size(); ++i)
            if (cf_output[i]) cf_idx.push_back(static_cast<int64_t>(i));

        if (plastic_pf_pc) update_pf_pc_weights(pf_idx, cf_idx, static_cast<double>(t));

        std::vector<double>& pc_ampa_inp = pc_ampa_inp_;
        pc_ampa_inp.assign(n_pc_total, 0.0);
        for (int64_t row : pf_idx) {
            const double* row_ptr = &pf_pc_wts[static_cast<std::size_t>(row) * n_pc_total];
            for (std::size_t c = 0; c < n_pc_total; ++c) pc_ampa_inp[c] += row_ptr[c];
        }
    }

    // MF-DCN (Luque 2016 Eqs. 5-6) and PC-DCN (Eq. 8) STDP for one sub-step. MFs fire at sub-step 0
    // (mf_idx). Each spike pair is counted once: a spike pairs with the earlier spikes already in
    // the traces, and same-sub-step pairs with k(0) = 1. PC i -> DCN i.
    void dcn_stdp_substep(int sub, const std::vector<uint8_t>& pc_spk, const std::vector<uint8_t>& dcn_spk) {
        mf_trace.advance();
        pc_trace_mf.advance();
        pc_trace.advance();
        dcn_trace.advance();
        if (plastic_mf_dcn && sub == 0) {
            // LTP: fixed jump at every MF spike; LTD against earlier PC spikes onto each DCN
            for (int64_t row : mf_idx) {
                double* w = &mf_dcn_wts[static_cast<std::size_t>(row) * n_dcn_total];
                for (std::size_t c = 0; c < n_dcn_total; ++c)
                    w[c] = std::clamp(w[c] + (MF_DCN_ALPHA - mf_dcn_beta * pc_trace_mf.C[c]), MF_DCN_W_MIN, MF_DCN_W_MAX);
            }
        }
        if (sub == 0)
            for (int64_t row : mf_idx) mf_trace.C[static_cast<std::size_t>(row)] += 1.0;
        if (plastic_mf_dcn) {
            // LTD: PC spikes now x MF spikes now and before
            const std::size_t n_mf_total = mf_trace.C.size();
            for (std::size_t col = 0; col < n_dcn_total; ++col) {
                if (!pc_spk[col]) continue;
                for (std::size_t r = 0; r < n_mf_total; ++r) {
                    double& w = mf_dcn_wts[r * n_dcn_total + col];
                    w = std::clamp(w - mf_dcn_beta * mf_trace.C[r], MF_DCN_W_MIN, MF_DCN_W_MAX);
                }
            }
        }
        pc_trace_mf.add(pc_spk);
        if (plastic_pc_dcn) {
            for (std::size_t i = 0; i < n_pc_total; ++i) {
                const double pre = pc_spk[i] ? 1.0 : 0.0, post = dcn_spk[i] ? 1.0 : 0.0;
                if (pre == 0.0 && post == 0.0) continue;
                const double dw = pc_dcn_ltp_max * (pre * dcn_trace.C[i] + post * pc_trace.C[i] + pre * post)
                                  - PC_DCN_LTD_MAX * pre;
                pc_dcn_wts[i] = std::clamp(pc_dcn_wts[i] + dw, PC_DCN_W_MIN, PC_DCN_W_MAX);
            }
        }
        pc_trace.add(pc_spk);
        dcn_trace.add(dcn_spk);
    }

    // PCs and DCNs over one tick in SUBSTEPS sub-steps. PF/MF/CF input arrives at sub-step 0;
    // a PC spike reaches its DCN in the same sub-step.
    const std::vector<uint8_t>& PC_DCN_steps(double dt) {
        PCinput();
        std::vector<double>& ampa_in = dcn_ampa_in_;
        std::vector<double>& nmda_in = dcn_nmda_in_;
        std::vector<double>& gaba_in = dcn_gaba_in_;
        // MF drive: sum of the weights from this tick's MFs, plus the CFs
        ampa_in.assign(n_dcn_total, 0.0);
        for (int64_t row : mf_idx) {
            const double* w = &mf_dcn_wts[static_cast<std::size_t>(row) * n_dcn_total];
            for (std::size_t i = 0; i < n_dcn_total; ++i) ampa_in[i] += w[i];
        }
        nmda_in.resize(n_dcn_total);
        gaba_in.resize(n_dcn_total);
        for (std::size_t i = 0; i < n_dcn_total; ++i) {
            const double cf = cf_output[i] ? 1.0 : 0.0;
            ampa_in[i] = W_CF_DCN_AMPA * cf + ampa_in[i];
            nmda_in[i] = W_CF_DCN_NMDA * cf;
        }
        const double h = dt / SUBSTEPS;
        pc_out.assign(n_pc_total, 0);
        dcnOut.assign(n_dcn_total, 0);
        for (int sub = 0; sub < SUBSTEPS; ++sub) {
            const bool first = sub == 0;
            const std::vector<uint8_t>& pc_spk = pcNeurons.step(h, first ? pc_ampa_inp_.data() : nullptr);
            for (std::size_t i = 0; i < n_dcn_total; ++i) gaba_in[i] = (pc_spk[i] ? 1.0 : 0.0) * pc_dcn_wts[i];
            const std::vector<uint8_t>& dcn_spk = dcnNeurons.step(h, first ? ampa_in.data() : nullptr,
                                                                  first ? nmda_in.data() : nullptr, gaba_in.data());
            dcn_stdp_substep(sub, pc_spk, dcn_spk);
            std::copy(pc_spk.begin(), pc_spk.end(), pc_sub.begin() + sub * n_pc_total);
            std::copy(dcn_spk.begin(), dcn_spk.end(), dcn_sub.begin() + sub * n_dcn_total);
            for (std::size_t i = 0; i < n_pc_total; ++i) pc_out[i] += pc_spk[i];
            for (std::size_t i = 0; i < n_dcn_total; ++i) dcnOut[i] += dcn_spk[i];
        }
        return dcnOut;
    }

    std::vector<double> dcnToTorque(const std::vector<uint8_t>& dcnOut, double /*dt*/) {
        const std::size_t rows = nJoints * 2;
        const std::size_t cols = dcnOut.size() / rows;

        std::vector<double> torques(rows, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            double s = 0.0;
            for (std::size_t c = 0; c < cols; ++c) s += static_cast<double>(dcnOut[r * cols + c]);
            torques[r] = s;
        }
        for (std::size_t r = 1; r < rows; r += 2) torques[r] *= -1.0;

        std::vector<double> joint_torques(nJoints, 0.0);
        for (std::size_t j = 0; j < nJoints; ++j)
            joint_torques[j] = torques[2 * j] + torques[2 * j + 1];

        // prevDCN[:-1] = prevDCN[1:]; prevDCN[-1] = torques
        for (std::size_t i = 0; i + 1 < 15; ++i)
            for (std::size_t j = 0; j < nJoints; ++j)
                prevDCN[i * nJoints + j] = prevDCN[(i + 1) * nJoints + j];
        for (std::size_t j = 0; j < nJoints; ++j) prevDCN[14 * nJoints + j] = joint_torques[j];

        std::vector<double> mean_prev(nJoints, 0.0);
        for (std::size_t j = 0; j < nJoints; ++j) {
            double s = 0.0;
            for (std::size_t i = 0; i < 15; ++i) s += prevDCN[i * nJoints + j];
            mean_prev[j] = s / 15.0;
        }

        std::vector<double> corr(nJoints);
        for (std::size_t j = 0; j < nJoints; ++j) corr[j] = TORQUE_ALPHA[j] * mean_prev[j];
        return corr;
    }

    std::vector<double> compute(const std::vector<double>& q, const std::vector<double>& qd,
                                 const std::vector<double>& qdes, const std::vector<double>& qddes,
                                 const std::vector<double>& qErr, const std::vector<double>& qdErr,
                                 double dt = 2e-3) {
        // input fiber layers
        granularLayer(restrictAngle(q), qd, restrictAngle(qdes), qddes, dt);
        climbingFibers(qErr, qdErr, dt);
        // now we have spikes from the PFs and the CFs in cf_output and pfs
        PC_DCN_steps(dt);
        // (Python checks `if dcnOut[150:199].any(): pass` here -- a no-op
        // left over from debugging. Omitted as genuinely dead code.)
        auto corr = dcnToTorque(dcnOut, dt);
        t += 1;
        return corr;
    }

private:
    // scratch buffers reused every tick instead of reallocated
    std::vector<std::size_t> gc_driven_;   // GCs given input last tick (cleared at the start of the next)
    std::vector<int64_t> pf_idx_, cf_idx_, hist_idx_, touched_rows_;
    std::vector<double> hist_time_;
    std::vector<uint8_t> row_touched_;   // per PF row, set while it is in touched_rows_
    std::vector<double> pc_ampa_inp_, dcn_ampa_in_, dcn_nmda_in_, dcn_gaba_in_;
};
