//! CAP: Class-Aware Predictive Placement of Heterogeneous Stateful Agents.
//!
//! This implementation follows the accompanying CAP specification (Sections 1–6).
//! Each node is modelled as a closed queueing network with one single-server
//! FCFS inference station and one infinite-server think-time station.
//!
//! # Mathematical model
//!
//! For each class c on a node:
//! - D_c: mean service demand on the reference node;
//! - S_c = D_c / v_n: mean service time on node n;
//! - Z_c: think time;
//! - C_c^2: squared coefficient of variation of service time (class-specific);
//! - R_c: inference residence time (waiting + service);
//! - W_c = R_c - S_c: queueing delay;
//! - T_c = R_c + Z_c: full cycle time;
//! - X_c = N_c / (Z_c + R_c): throughput;
//! - L_c = X_c R_c: inference-station occupancy;
//! - Lthink_c = X_c Z_c: think-station occupancy;
//! - U_c = X_c S_c: class-specific server utilization contribution;
//! - rho = sum_c U_c: total server utilization.
//!
//! PREDICT uses the Bard–Schweitzer occupancy approximation and the
//! residual-service correction from Equations (5)–(12) of the specification:
//!
//! R_c = S_c + sum_r S_r [ A_(r|c) + U_(r|c) (C_r^2 - 1)/2 ].
//!
//! The own-class terms are scaled by (N_c - 1)/N_c. The variability used in
//! the residual correction is that of the *service class r being encountered*.
//!
//! # Class-specific variability
//!
//! `AgentProfile.service_cv` and `Agent.service_cv` hold C_c, not C_c^2.
//! PREDICT squares this value exactly once. The class parser accepts
//! `name=service:think:growth:cv`; the fourth field is optional and defaults
//! to 0.30. The legacy `EDGELESS_INTELLIGENT_CV` environment variable sets
//! the default CV for all configured classes unless a class explicitly
//! supplies its own fourth field (see `parse_classes_with_default_cv`).
//!
//! # Optional age-dependent service growth (extension, not in the PDF)
//!
//! `growth_per_round` is an optional workload extension retained from the
//! earlier prototype. It is not part of Equations (1)–(16) in the PDF. It
//! changes the reference demand D of an agent before that agent is passed to
//! PREDICT. Set it to zero to reproduce the PDF's fixed-demand model.
//!
//! # Arrival-conditioned utilization diagnostic
//!
//! Equation (10) assumes sum_r U_(r|c) <= 1 for every arriving class c.
//! PREDICT reports each such sum and a boolean diagnostic. It does not silently
//! clamp or renormalize the estimates: a violation is exposed to the caller
//! because it indicates that the approximation/input regime needs inspection.
//!
//! # CAP placement
//!
//! For each feasible candidate node, CAP evaluates the post-placement
//! population, computes the global makespan G_n and marginal slowdown Delta_n,
//! retains candidates satisfying G_n <= (1 + epsilon) G_min, then chooses the
//! admissible candidate with minimum Delta_n. Ties are resolved by lower
//! post-placement local makespan, lower static power, fewer agents, then node id.

use std::collections::HashMap;

const DEFAULT_CV: f64 = 0.30;
const GAMMA: f64 = 0.5;
const DELTA: f64 = 1e-9;
const TIE: f64 = 1e-9;
const UTIL_TOL: f64 = 1e-9;

/// Per-agent workload declaration, measured on the reference node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AgentProfile {
    /// Mean inference service demand on the reference node, in seconds.
    pub service_s: f64,
    /// Fixed delay between receiving a response and sending the next request.
    pub think_s: f64,
    /// Optional fractional service-demand growth per completed round.
    /// This is an extension and is not part of the current CAP PDF.
    pub growth_per_round: f64,
    /// Service-time coefficient of variation C_c (not C_c squared).
    pub service_cv: f64,
}

impl AgentProfile {
    /// Return the reference-node demand after `age_s` seconds.
    /// Set `growth_per_round = 0` for the fixed-demand PDF model.
    pub fn effective_service(&self, age_s: f64) -> f64 {
        let cycle = (self.service_s + self.think_s).max(1e-9);
        let completed_rounds = (age_s.max(0.0) / cycle).floor();
        self.service_s * (1.0 + self.growth_per_round.max(0.0) * completed_rounds)
    }

    pub fn agent(&self, age_s: f64) -> Agent {
        Agent {
            service_s: self.effective_service(age_s).max(1e-9),
            think_s: self.think_s.max(0.0),
            service_cv: self.service_cv.max(0.0),
        }
    }
}

/// One agent as seen by the queueing model.
/// `service_s` is D_c: reference-node demand, not node-scaled S_c.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Agent {
    pub service_s: f64,
    pub think_s: f64,
    /// Service-time coefficient of variation C_c (not C_c squared).
    pub service_cv: f64,
}

impl Agent {
    pub fn new(service_s: f64, think_s: f64, service_cv: f64) -> Self {
        Self {
            service_s: service_s.max(1e-9),
            think_s: think_s.max(0.0),
            service_cv: service_cv.max(0.0),
        }
    }
}

/// Runtime policy and class configuration.
#[derive(Debug, Clone)]
pub struct Params {
    pub classes: HashMap<String, AgentProfile>,
    /// Fractional tolerance epsilon used by the first CAP stage.
    pub epsilon: f64,
    /// Default coefficient of variation for profiles without a class-specific
    /// value. Kept for configuration compatibility; each Agent carries its CV.
    pub service_cv: f64,
    pub llm_class_type: String,
    pub default_static_power_mw: f64,
    pub max_iterations: usize,
    /// Damping factor gamma, 0 < gamma <= 1.
    pub damping: f64,
    /// Absolute convergence tolerance on response-time updates, in seconds.
    pub convergence_tolerance: f64,
}

impl Default for Params {
    fn default() -> Self {
        let mut classes = HashMap::new();
        classes.insert(
            "mouse".to_string(),
            AgentProfile { service_s: 1.551, think_s: 18.0, growth_per_round: 0.0, service_cv: DEFAULT_CV },
        );
        classes.insert(
            "elephant".to_string(),
            AgentProfile { service_s: 6.268, think_s: 18.0, growth_per_round: 0.0, service_cv: DEFAULT_CV },
        );
        Self {
            classes,
            epsilon: 0.10,
            service_cv: DEFAULT_CV,
            llm_class_type: "ollama".to_string(),
            default_static_power_mw: 10_000.0,
            max_iterations: 200,
            damping: GAMMA,
            convergence_tolerance: DELTA,
        }
    }
}

impl Params {
    /// Read optional orchestrator configuration from environment variables.
    ///
    /// `EDGELESS_INTELLIGENT_CLASSES` accepts
    /// `name=service:think:growth:cv,...`.
    /// `EDGELESS_INTELLIGENT_CV` supplies the default CV for entries that omit
    /// the fourth field. `EDGELESS_INTELLIGENT_EPSILON`,
    /// `EDGELESS_INTELLIGENT_LLM_CLASS`, and
    /// `EDGELESS_INTELLIGENT_STATIC_POWER_MW` retain their previous meanings.
    pub fn from_env() -> Self {
        let mut p = Self::default();
        if let Some(cv) = env_f64("EDGELESS_INTELLIGENT_CV") {
            p.service_cv = cv.max(0.0);
        }
        if let Ok(spec) = std::env::var("EDGELESS_INTELLIGENT_CLASSES") {
            let parsed = parse_classes_with_default_cv(&spec, p.service_cv);
            if !parsed.is_empty() {
                p.classes = parsed;
            }
        } else if let Some(cv) = env_f64("EDGELESS_INTELLIGENT_CV") {
            for profile in p.classes.values_mut() {
                profile.service_cv = cv.max(0.0);
            }
        }
        if let Some(eps) = env_f64("EDGELESS_INTELLIGENT_EPSILON") {
            p.epsilon = eps.max(0.0);
        }
        if let Ok(value) = std::env::var("EDGELESS_INTELLIGENT_LLM_CLASS") {
            if !value.is_empty() { p.llm_class_type = value; }
        }
        if let Some(power) = env_f64("EDGELESS_INTELLIGENT_STATIC_POWER_MW") {
            p.default_static_power_mw = power.max(0.0);
        }
        if let Some(iters) = std::env::var("EDGELESS_INTELLIGENT_MAX_ITERATIONS")
            .ok().and_then(|x| x.parse::<usize>().ok()) {
            p.max_iterations = iters.max(1);
        }
        if let Some(gamma) = env_f64("EDGELESS_INTELLIGENT_DAMPING") {
            if gamma > 0.0 && gamma <= 1.0 { p.damping = gamma; }
        }
        if let Some(delta) = env_f64("EDGELESS_INTELLIGENT_DELTA") {
            if delta > 0.0 { p.convergence_tolerance = delta; }
        }
        p
    }

    /// Resolve an agent profile from component annotations.
    /// Supported overrides: `agent_service_s`, `agent_think_s`,
    /// `agent_growth`, and `agent_service_cv`.
    pub fn profile_from(&self, map: &HashMap<String, String>) -> Option<AgentProfile> {
        let base = map.get("agent_class").and_then(|name| self.classes.get(name)).copied();
        let service = map.get("agent_service_s").and_then(|v| v.parse::<f64>().ok());
        if base.is_none() && service.is_none() { return None; }
        let mut profile = base.unwrap_or(AgentProfile {
            service_s: 1.0,
            think_s: 0.0,
            growth_per_round: 0.0,
            service_cv: self.service_cv,
        });
        if let Some(v) = service { profile.service_s = v; }
        if let Some(v) = map.get("agent_think_s").and_then(|v| v.parse::<f64>().ok()) { profile.think_s = v; }
        if let Some(v) = map.get("agent_growth").and_then(|v| v.parse::<f64>().ok()) { profile.growth_per_round = v; }
        if let Some(v) = map.get("agent_service_cv").and_then(|v| v.parse::<f64>().ok()) { profile.service_cv = v; }
        if profile.service_s.is_finite() && profile.service_s > 0.0
            && profile.think_s.is_finite() && profile.think_s >= 0.0
            && profile.service_cv.is_finite() && profile.service_cv >= 0.0
            && profile.growth_per_round.is_finite() && profile.growth_per_round >= 0.0 {
            Some(profile)
        } else {
            None
        }
    }
}

fn env_f64(key: &str) -> Option<f64> {
    std::env::var(key).ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|v| v.is_finite())
}

/// Parse class declarations. Format: `name=service:think:growth:cv`.
/// The growth and CV fields are optional; omitted CV uses `default_cv`.
pub fn parse_classes_with_default_cv(spec: &str, default_cv: f64) -> HashMap<String, AgentProfile> {
    let mut result = HashMap::new();
    for entry in spec.split(',') {
        let Some((name, values)) = entry.split_once('=') else { continue };
        let name = name.trim();
        if name.is_empty() { continue; }
        let fields: Vec<&str> = values.split(':').collect();
        let parse = |index: usize, fallback: f64| -> Option<f64> {
            fields.get(index).map(|s| s.trim().parse::<f64>().ok()).unwrap_or(Some(fallback))
        };
        let (Some(service), Some(think), Some(growth), Some(cv)) = (
            parse(0, f64::NAN), parse(1, 0.0), parse(2, 0.0), parse(3, default_cv),
        ) else { continue };
        if !service.is_finite() || service <= 0.0 || !think.is_finite() || think < 0.0
            || !growth.is_finite() || growth < 0.0 || !cv.is_finite() || cv < 0.0 { continue; }
        result.insert(name.to_string(), AgentProfile {
            service_s: service, think_s: think, growth_per_round: growth, service_cv: cv,
        });
    }
    result
}

/// Backwards-compatible parser using the default CV of 0.30.
pub fn parse_classes(spec: &str) -> HashMap<String, AgentProfile> {
    parse_classes_with_default_cv(spec, DEFAULT_CV)
}

/// Parse a node label of the form `key=value` into a floating-point number.
pub fn label_f64(labels: &[String], key: &str) -> Option<f64> {
    let prefix = format!("{}=", key);
    labels.iter().find_map(|label| label.strip_prefix(&prefix).and_then(|v| v.trim().parse::<f64>().ok()))
}

/// Complete per-class output of PREDICT.
#[derive(Debug, Clone, PartialEq)]
pub struct ClassMetrics {
    /// Number of agents in this service class.
    pub population: usize,
    pub reference_demand_s: f64,
    pub service_s: f64,
    pub think_s: f64,
    pub service_cv: f64,
    pub response_s: f64,
    pub queueing_s: f64,
    pub cycle_s: f64,
    /// Aggregate completed rounds per second for this class.
    pub throughput_per_s: f64,
    /// Expected number of this class's agents at the inference station.
    pub server_occupancy: f64,
    /// Expected number of this class's agents at the think-time station.
    pub think_occupancy: f64,
    pub utilization: f64,
}

/// PREDICT result. Agent-indexed vectors preserve input order and repeat the
/// associated class metrics for agents in the same class. `classes` contains
/// aggregate metrics for each statistically identical (D, Z, CV) class. The
/// aggregate population, occupancy, and throughput fields sum those classes.
#[derive(Debug, Clone, PartialEq)]
pub struct Prediction {
    pub response_s: Vec<f64>,
    pub queueing_s: Vec<f64>,
    pub cycle_s: Vec<f64>,
    pub throughput_per_s: Vec<f64>,
    pub server_occupancy: Vec<f64>,
    pub think_occupancy: Vec<f64>,
    pub classes: Vec<ClassMetrics>,
    /// Total number of agents represented by all predicted classes.
    pub population: usize,
    /// Expected number of agents at the inference station (queue + service).
    pub inference_population: f64,
    /// Expected number of agents at the think-time station.
    pub thinking_population: f64,
    /// Aggregate completed rounds per second across all classes.
    pub total_throughput_per_s: f64,
    pub max_cycle_s: f64,
    pub slowdown_sum: f64,
    pub utilisation: f64,
    /// One sum over r for each arriving class c: sum_r U_(r|c).
    pub arrival_utilization_sums: Vec<f64>,
    /// True iff every arrival-conditioned utilization sum satisfies Eq. (10).
    pub equation_10_satisfied: bool,
    pub converged: bool,
    pub iterations: usize,
    /// Maximum absolute response-time update at termination (seconds).
    pub final_residual_s: f64,
}

impl Prediction {
    fn empty() -> Self {
        Self {
            response_s: vec![], queueing_s: vec![], cycle_s: vec![],
            throughput_per_s: vec![], server_occupancy: vec![], think_occupancy: vec![],
            classes: vec![], population: 0, inference_population: 0.0,
            thinking_population: 0.0, total_throughput_per_s: 0.0,
            max_cycle_s: 0.0, slowdown_sum: 0.0, utilisation: 0.0,
            arrival_utilization_sums: vec![], equation_10_satisfied: true,
            converged: true, iterations: 0, final_residual_s: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
struct ClassState {
    population: usize,
    demand: f64,
    service: f64,
    think: f64,
    cv: f64,
}

/// Predict the closed-network performance on a node.
///
/// `capacity` is v_n, with 1.0 denoting the reference node. Each Agent
/// supplies its own class-specific service CV. This convenience entry point
/// uses gamma=0.5 and delta=1e-9.
pub fn predict_on(agents: &[Agent], capacity: f64, max_iterations: usize) -> Prediction {
    predict_on_config(agents, capacity, max_iterations, GAMMA, DELTA)
}

pub fn predict(agents: &[Agent], max_iterations: usize) -> Prediction {
    predict_on(agents, 1.0, max_iterations)
}

pub fn predict_on_with_params(agents: &[Agent], capacity: f64, params: &Params) -> Prediction {
    predict_on_config(agents, capacity, params.max_iterations, params.damping, params.convergence_tolerance)
}

fn predict_on_config(agents: &[Agent], capacity: f64, max_iterations: usize, gamma: f64, tolerance: f64) -> Prediction {
    if agents.is_empty() { return Prediction::empty(); }
    let v = if capacity.is_finite() && capacity > 0.0 { capacity } else { 1e-9 };

    // Group by exact (D, Z, C) tuple. Agents with different variability are
    // distinct service classes even if their means and think times coincide.
    let mut keys: Vec<(u64, u64, u64)> = Vec::new();
    let mut classes: Vec<ClassState> = Vec::new();
    let mut class_of_agent = Vec::with_capacity(agents.len());
    for agent in agents {
        let d = agent.service_s.max(1e-9);
        let z = agent.think_s.max(0.0);
        let cv = agent.service_cv.max(0.0);
        let key = (d.to_bits(), z.to_bits(), cv.to_bits());
        let index = match keys.iter().position(|existing| *existing == key) {
            Some(index) => index,
            None => {
                keys.push(key);
                classes.push(ClassState { population: 0, demand: d, service: d / v, think: z, cv });
                keys.len() - 1
            }
        };
        classes[index].population += 1;
        class_of_agent.push(index);
    }

    let count = classes.len();
    let mut response: Vec<f64> = classes.iter().map(|c| c.service).collect();
    let mut throughput: Vec<f64> = classes.iter()
        .map(|c| c.population as f64 / (c.think + c.service)).collect();
    let mut occupancy: Vec<f64> = classes.iter().zip(&throughput)
        .map(|(c, x)| x * c.service).collect();

    let mut converged = false;
    let mut iterations = 0;
    let mut final_residual = f64::INFINITY;
    let iteration_limit = max_iterations.max(1);
    let gamma = if gamma.is_finite() && gamma > 0.0 && gamma <= 1.0 { gamma } else { GAMMA };
    let tolerance = if tolerance.is_finite() && tolerance > 0.0 { tolerance } else { DELTA };

    for iteration in 1..=iteration_limit {
        let mut next_response = vec![0.0; count];
        for arriving_class in 0..count {
            let own_scale = (classes[arriving_class].population - 1) as f64
                / classes[arriving_class].population as f64;
            let mut queue_component = 0.0;
            for encountered_class in 0..count {
                let (a_seen, u_seen) = if encountered_class == arriving_class {
                    (own_scale * occupancy[encountered_class],
                     own_scale * throughput[encountered_class] * classes[encountered_class].service)
                } else {
                    (occupancy[encountered_class],
                     throughput[encountered_class] * classes[encountered_class].service)
                };
                let residual_factor = (classes[encountered_class].cv.powi(2) - 1.0) / 2.0;
                queue_component += classes[encountered_class].service
                    * (a_seen + u_seen * residual_factor);
            }
            // Direct implementation of Eq. (11); no hidden utilization
            // renormalization or class-independent CV substitution.
            let target = classes[arriving_class].service + queue_component;
            next_response[arriving_class] = (1.0 - gamma) * response[arriving_class] + gamma * target;
        }

        final_residual = next_response.iter().zip(&response)
            .map(|(new, old)| (new - old).abs()).fold(0.0_f64, f64::max);
        response = next_response;
        for c in 0..count {
            throughput[c] = classes[c].population as f64 / (classes[c].think + response[c]);
            occupancy[c] = throughput[c] * response[c];
        }
        iterations = iteration;
        if final_residual < tolerance {
            converged = true;
            break;
        }
    }

    // Recompute all reported metrics from the final fixed-point estimates.
    let mut class_metrics = Vec::with_capacity(count);
    let mut max_cycle = 0.0_f64;
    let mut total_utilization = 0.0_f64;
    for c in 0..count {
        let cycle = response[c] + classes[c].think;
        let queue = response[c] - classes[c].service;
        let think_occupancy = throughput[c] * classes[c].think;
        let utilization = throughput[c] * classes[c].service;
        max_cycle = max_cycle.max(cycle);
        total_utilization += utilization;
        class_metrics.push(ClassMetrics {
            population: classes[c].population,
            reference_demand_s: classes[c].demand,
            service_s: classes[c].service,
            think_s: classes[c].think,
            service_cv: classes[c].cv,
            response_s: response[c],
            queueing_s: queue,
            cycle_s: cycle,
            throughput_per_s: throughput[c],
            server_occupancy: occupancy[c],
            think_occupancy,
            utilization,
        });
    }

    // Eq. (10): calculate sum_r U_(r|c) for each arriving class c.
    let mut arrival_utilization_sums = vec![0.0; count];
    for arriving_class in 0..count {
        let own_scale = (classes[arriving_class].population - 1) as f64
            / classes[arriving_class].population as f64;
        for encountered_class in 0..count {
            let u = throughput[encountered_class] * classes[encountered_class].service;
            arrival_utilization_sums[arriving_class] += if encountered_class == arriving_class {
                own_scale * u
            } else { u };
        }
    }
    let equation_10_satisfied = arrival_utilization_sums.iter()
        .all(|sum| *sum <= 1.0 + UTIL_TOL);

    let mut response_by_agent = Vec::with_capacity(agents.len());
    let mut queue_by_agent = Vec::with_capacity(agents.len());
    let mut cycle_by_agent = Vec::with_capacity(agents.len());
    let mut throughput_by_agent = Vec::with_capacity(agents.len());
    let mut server_occupancy_by_agent = Vec::with_capacity(agents.len());
    let mut think_occupancy_by_agent = Vec::with_capacity(agents.len());
    let mut slowdown_sum = 0.0;
    for (index, agent) in agents.iter().enumerate() {
        let c = class_of_agent[index];
        response_by_agent.push(response[c]);
        queue_by_agent.push(response[c] - classes[c].service);
        cycle_by_agent.push(response[c] + classes[c].think);
        throughput_by_agent.push(throughput[c]);
        server_occupancy_by_agent.push(occupancy[c]);
        think_occupancy_by_agent.push(throughput[c] * classes[c].think);
        slowdown_sum += response[c] / agent.service_s.max(1e-9);
    }

    // Machine-readable prediction records. These are emitted by the Rust
    // predictor itself so the logged values are exactly the values used by
    // placement, rather than a later reimplementation in analysis code.
    let run_id = std::env::var("EDGELESS_RUN_ID").unwrap_or_else(|_| "unknown".to_string());
    for (class_index, metrics) in class_metrics.iter().enumerate() {
        log::info!(
            "CAP_PREDICTION run_id={} population={} class_index={} reference_demand_s={:.9} service_s={:.9} think_s={:.9} service_cv={:.9} response_s={:.9} queueing_s={:.9} cycle_s={:.9} throughput_per_s={:.12} server_occupancy={:.9} think_occupancy={:.9} utilisation={:.9} converged={} iterations={} final_residual_s={:.12} equation_10_satisfied={} capacity={:.9}",
            run_id,
            agents.len(),
            class_index,
            metrics.reference_demand_s,
            metrics.service_s,
            metrics.think_s,
            metrics.service_cv,
            metrics.response_s,
            metrics.queueing_s,
            metrics.cycle_s,
            metrics.throughput_per_s,
            metrics.server_occupancy,
            metrics.think_occupancy,
            metrics.utilization,
            converged,
            iterations,
            final_residual,
            equation_10_satisfied,
            v,
        );
    }

    let population = class_metrics.iter().map(|class| class.population).sum();
    let inference_population = class_metrics.iter().map(|class| class.server_occupancy).sum();
    let thinking_population = class_metrics.iter().map(|class| class.think_occupancy).sum();
    let total_throughput_per_s = class_metrics.iter().map(|class| class.throughput_per_s).sum();

    Prediction {
        response_s: response_by_agent,
        queueing_s: queue_by_agent,
        cycle_s: cycle_by_agent,
        throughput_per_s: throughput_by_agent,
        server_occupancy: server_occupancy_by_agent,
        think_occupancy: think_occupancy_by_agent,
        classes: class_metrics,
        population,
        inference_population,
        thinking_population,
        total_throughput_per_s,
        max_cycle_s: max_cycle,
        slowdown_sum,
        utilisation: total_utilization,
        arrival_utilization_sums,
        equation_10_satisfied,
        converged,
        iterations,
        final_residual_s: final_residual,
    }
}

/// One node eligible for a placement decision. Hardware, memory, deployment,
/// and other non-population constraints should be applied before constructing
/// the candidate slice. `max_agents` implements the PDF's population limit.
#[derive(Debug, Clone)]
pub struct Candidate<K> {
    pub node: K,
    pub agents: Vec<Agent>,
    pub static_power_mw: f64,
    pub capacity: f64,
    pub max_agents: Option<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Decision<K> {
    pub node: K,
    pub predicted_max_cycle_s: f64,
    pub best_max_cycle_s: f64,
    pub delta_slowdown: f64,
    pub arriving_slowdown: f64,
    pub admissible: usize,
    pub considered: usize,
    /// False if any prediction used in this decision hit its iteration limit.
    pub predictions_converged: bool,
    /// False if Eq. (10) was violated by any relevant node prediction.
    pub equation_10_satisfied: bool,
}

fn feasible<K>(candidate: &Candidate<K>) -> bool {
    candidate.max_agents.map(|limit| candidate.agents.len() < limit).unwrap_or(true)
}

fn predict_candidate<K>(candidate: &Candidate<K>, params: &Params) -> Prediction {
    predict_on_with_params(&candidate.agents, candidate.capacity, params)
}

/// CAP placement policy (Equations 13–16).
///
/// `others_max_cycle_s` is the maximum predicted cycle time on nodes omitted
/// from `candidates` (for example, nodes excluded by sticky placement rules).
/// Pass zero if every node hosting agents is included.
pub fn choose<K: Copy + Ord>(
    candidates: &[Candidate<K>],
    arriving: Agent,
    others_max_cycle_s: f64,
    params: &Params,
) -> Option<Decision<K>> {
    let before: Vec<Prediction> = candidates.iter().map(|c| predict_candidate(c, params)).collect();
    struct Evaluation<K> {
        node: K, global: f64, delta: f64, local_after: f64,
        arriving_slowdown: f64, power: f64, count: usize,
        predictions_converged: bool, equation_10_satisfied: bool,
    }
    let mut evaluations = Vec::new();
    for (index, candidate) in candidates.iter().enumerate() {
        if !feasible(candidate) { continue; }
        let mut after_agents = candidate.agents.clone();
        after_agents.push(arriving);
        let after = predict_on_with_params(&after_agents, candidate.capacity, params);
        let other_max = before.iter().enumerate()
            .filter(|(other_index, _)| *other_index != index)
            .map(|(_, prediction)| prediction.max_cycle_s)
            .fold(others_max_cycle_s, f64::max);
        evaluations.push(Evaluation {
            node: candidate.node,
            global: other_max.max(after.max_cycle_s),
            delta: after.slowdown_sum - before[index].slowdown_sum,
            local_after: after.max_cycle_s,
            arriving_slowdown: after.response_s.last().copied().unwrap_or(arriving.service_s)
                / arriving.service_s.max(1e-9),
            power: candidate.static_power_mw,
            count: candidate.agents.len(),
            predictions_converged: after.converged && before.iter().all(|p| p.converged),
            equation_10_satisfied: after.equation_10_satisfied
                && before.iter().all(|p| p.equation_10_satisfied),
        });
    }
    if evaluations.is_empty() { return None; }
    let best = evaluations.iter().map(|e| e.global).fold(f64::INFINITY, f64::min);
    let bound = best * (1.0 + params.epsilon.max(0.0)) + TIE;
    let considered = evaluations.len();
    let mut admissible: Vec<Evaluation<K>> = evaluations.into_iter()
        .filter(|e| e.global <= bound).collect();
    let admissible_count = admissible.len();
    admissible.sort_by(|a, b| cmp_f(a.delta, b.delta)
        .then(cmp_f(a.local_after, b.local_after))
        .then(cmp_f(a.power, b.power))
        .then(a.count.cmp(&b.count))
        .then(a.node.cmp(&b.node)));
    let winner = &admissible[0];
    Some(Decision {
        node: winner.node,
        predicted_max_cycle_s: winner.global,
        best_max_cycle_s: best,
        delta_slowdown: winner.delta,
        arriving_slowdown: winner.arriving_slowdown,
        admissible: admissible_count,
        considered,
        predictions_converged: winner.predictions_converged,
        equation_10_satisfied: winner.equation_10_satisfied,
    })
}

/// Weighted least-loaded baseline: minimize total reference demand after
/// placement divided by node capacity. Queueing predictions do not influence
/// the selected node.
pub fn choose_wll<K: Copy + Ord>(
    candidates: &[Candidate<K>], arriving: Agent, params: &Params,
) -> Option<Decision<K>> {
    let winner = candidates.iter().filter(|c| feasible(c)).min_by(|a, b| {
        let load_a = (a.agents.iter().map(|x| x.service_s).sum::<f64>() + arriving.service_s)
            / a.capacity.max(1e-9);
        let load_b = (b.agents.iter().map(|x| x.service_s).sum::<f64>() + arriving.service_s)
            / b.capacity.max(1e-9);
        cmp_f(load_a, load_b).then(cmp_f(a.static_power_mw, b.static_power_mw))
            .then(a.agents.len().cmp(&b.agents.len())).then(a.node.cmp(&b.node))
    })?;
    baseline_record(winner, arriving, params, candidates.iter().filter(|c| feasible(c)).count())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CountRule {
    Plain,
    CapacityNormalised,
}

/// Count-based baseline. `CapacityNormalised` is CLL as defined in the code
/// prototype: minimize (number of agents after placement)/capacity.
pub fn choose_count<K: Copy + Ord>(
    candidates: &[Candidate<K>], arriving: Agent, params: &Params, rule: CountRule,
) -> Option<Decision<K>> {
    let winner = candidates.iter().filter(|c| feasible(c)).min_by(|a, b| {
        let cost = |c: &Candidate<K>| match rule {
            CountRule::Plain => c.agents.len() as f64,
            CountRule::CapacityNormalised => (c.agents.len() as f64 + 1.0) / c.capacity.max(1e-9),
        };
        cmp_f(cost(a), cost(b)).then(cmp_f(a.static_power_mw, b.static_power_mw))
            .then(a.agents.len().cmp(&b.agents.len())).then(a.node.cmp(&b.node))
    })?;
    baseline_record(winner, arriving, params, candidates.iter().filter(|c| feasible(c)).count())
}

pub fn choose_cll<K: Copy + Ord>(
    candidates: &[Candidate<K>], arriving: Agent, params: &Params,
) -> Option<Decision<K>> {
    choose_count(candidates, arriving, params, CountRule::CapacityNormalised)
}

fn baseline_record<K: Copy>(
    chosen: &Candidate<K>, arriving: Agent, params: &Params, considered: usize,
) -> Option<Decision<K>> {
    let before = predict_on_with_params(&chosen.agents, chosen.capacity, params);
    let mut after_agents = chosen.agents.clone();
    after_agents.push(arriving);
    let after = predict_on_with_params(&after_agents, chosen.capacity, params);
    Some(Decision {
        node: chosen.node,
        predicted_max_cycle_s: after.max_cycle_s,
        best_max_cycle_s: after.max_cycle_s,
        delta_slowdown: after.slowdown_sum - before.slowdown_sum,
        arriving_slowdown: after.response_s.last().copied().unwrap_or(arriving.service_s)
            / arriving.service_s.max(1e-9),
        admissible: considered,
        considered,
        predictions_converged: before.converged && after.converged,
        equation_10_satisfied: before.equation_10_satisfied && after.equation_10_satisfied,
    })
}

fn cmp_f(a: f64, b: f64) -> std::cmp::Ordering {
    if (a - b).abs() <= TIE { std::cmp::Ordering::Equal }
    else if a < b { std::cmp::Ordering::Less }
    else { std::cmp::Ordering::Greater }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ITERATIONS: usize = 5_000;
    fn agent(service: f64, think: f64, cv: f64) -> Agent { Agent::new(service, think, cv) }
    fn mouse() -> Agent { agent(1.551, 18.0, 0.30) }
    fn elephant() -> Agent { agent(6.268, 18.0, 0.30) }
    fn node(id: u32, agents: Vec<Agent>, capacity: f64, power: f64) -> Candidate<u32> {
        Candidate { node: id, agents, static_power_mw: power, capacity, max_agents: None }
    }
    fn close(a: f64, b: f64, tol: f64) -> bool { (a - b).abs() <= tol }

    fn exact_single_class_mva(n: usize, service: f64, think: f64) -> f64 {
        let mut occupancy = 0.0;
        let mut response = service;
        for population in 1..=n {
            response = service * (1.0 + occupancy);
            let throughput = population as f64 / (think + response);
            occupancy = throughput * response;
        }
        response
    }

    #[test]
    fn parser_supports_class_specific_cv_and_defaults() {
        let classes = parse_classes_with_default_cv(
            "mouse=0.95:18:0:0.2,elephant=5.44:18:0,bad=0:1:0:0.3", 0.4);
        assert_eq!(classes.len(), 2);
        assert!(close(classes["mouse"].service_cv, 0.2, 1e-12));
        assert!(close(classes["elephant"].service_cv, 0.4, 1e-12));
    }

    #[test]
    fn age_growth_is_explicit_optional_extension() {
        let profile = AgentProfile { service_s: 2.0, think_s: 8.0, growth_per_round: 0.1, service_cv: 0.3 };
        assert!(close(profile.effective_service(9.9), 2.0, 1e-12));
        assert!(close(profile.effective_service(10.0), 2.2, 1e-12));
    }

    #[test]
    fn empty_population_returns_zero_metrics() {
        let p = predict(&[], ITERATIONS);
        assert!(p.response_s.is_empty());
        assert_eq!(p.utilisation, 0.0);
        assert!(p.equation_10_satisfied);
        assert!(p.converged);
    }

    #[test]
    fn single_agent_has_no_queue_and_metrics_obey_little_law() {
        let p = predict(&[elephant()], ITERATIONS);
        assert!(close(p.response_s[0], 6.268, 1e-9));
        assert!(close(p.queueing_s[0], 0.0, 1e-9));
        assert!(close(p.cycle_s[0], 24.268, 1e-9));
        assert!(close(p.think_occupancy[0] + p.server_occupancy[0], 1.0, 1e-9));
        assert!(p.equation_10_satisfied);
    }
    #[test]
    fn class_specific_cv_changes_residual_correction() {
        let low_cv = predict(&[agent(1.0, 2.0, 0.1), agent(3.0, 2.0, 0.1)], ITERATIONS);
        let high_cv = predict(&[agent(1.0, 2.0, 2.0), agent(3.0, 2.0, 0.1)], ITERATIONS);
        assert!(high_cv.response_s[1] > low_cv.response_s[1]);
        assert_eq!(high_cv.classes.len(), 2);
    }

    #[test]
    fn prediction_exposes_all_pdf_metrics() {
        let p = predict(&[mouse(), mouse(), elephant()], ITERATIONS);
        assert_eq!(p.response_s.len(), 3);
        assert_eq!(p.queueing_s.len(), 3);
        assert_eq!(p.cycle_s.len(), 3);
        assert_eq!(p.throughput_per_s.len(), 3);
        assert_eq!(p.server_occupancy.len(), 3);
        assert_eq!(p.think_occupancy.len(), 3);
        assert_eq!(p.classes.len(), 2);
        for class in &p.classes {
            assert!(close(class.response_s, class.queueing_s + class.service_s, 1e-8));
            assert!(close(class.cycle_s, class.response_s + class.think_s, 1e-8));
            assert!(close(class.server_occupancy, class.throughput_per_s * class.response_s, 1e-8));
            assert!(close(class.think_occupancy, class.throughput_per_s * class.think_s, 1e-8));
        }
    }

    #[test]
    fn equation_10_is_reported_for_each_arriving_class() {
        let p = predict(&[mouse(), mouse(), elephant()], ITERATIONS);
        assert_eq!(p.arrival_utilization_sums.len(), 2);
        assert!(p.arrival_utilization_sums.iter().all(|u| *u <= 1.0 + UTIL_TOL));
        assert!(p.equation_10_satisfied);
    }

    #[test]
    fn capacity_scales_service_and_utilization() {
        let agents = [elephant(), elephant()];
        let slow = predict_on(&agents, 1.0, ITERATIONS);
        let fast = predict_on(&agents, 2.0, ITERATIONS);
        assert!(fast.response_s[0] < slow.response_s[0]);
        assert!(fast.utilisation < slow.utilisation);
    }

    #[test]
    fn convergence_status_and_iteration_count_are_exposed() {
        let p = predict(&[mouse(), elephant(), elephant()], ITERATIONS);
        assert!(p.converged);
        assert!(p.iterations > 0);
        assert!(p.final_residual_s < DELTA);
    }

    #[test]
    fn cap_respects_two_stage_selection_and_feasibility() {
        let candidates = [
            node(1, vec![elephant(), elephant()], 1.0, 5.0),
            node(2, vec![mouse()], 1.0, 1.0),
        ];
        let decision = choose(&candidates, mouse(), 0.0, &Params::default()).unwrap();
        assert!(decision.predicted_max_cycle_s <= decision.best_max_cycle_s * 1.10 + 1e-6);
        assert_eq!(decision.considered, 2);
        assert!(decision.predictions_converged);
        assert!(decision.equation_10_satisfied);
        let mut full = node(3, vec![mouse()], 1.0, 0.0);
        full.max_agents = Some(1);
        assert!(choose(&[full], mouse(), 0.0, &Params::default()).is_none());
    }

    #[test]
    fn baselines_keep_prediction_out_of_their_cost_function() {
        let candidates = [node(1, vec![elephant()], 1.0, 0.0), node(2, vec![mouse(); 4], 1.0, 0.0)];
        assert_eq!(choose_wll(&candidates, mouse(), &Params::default()).unwrap().node, 2);
        let count_candidates = [node(1, vec![mouse()], 1.0, 0.0), node(2, vec![mouse(); 3], 4.0, 0.0)];
        assert_eq!(choose_cll(&count_candidates, mouse(), &Params::default()).unwrap().node, 2);
    }
}
