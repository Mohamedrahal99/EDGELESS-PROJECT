// SPDX-FileCopyrightText: © 2023 Technical University of Munich, Chair of Connected Mobility
// SPDX-FileCopyrightText: © 2023 Claudio Cicconetti <c.cicconetti@iit.cnr.it>
// SPDX-FileCopyrightText: © 2023 Siemens AG
// SPDX-License-Identifier: MIT

use futures::{SinkExt, StreamExt};
use itertools::Itertools;
use rand::SeedableRng;
use rand::seq::SliceRandom;

use crate::active_instance::ActiveInstance;

#[derive(Debug)]
enum Pid {
    // 0: node_id, pid
    Function(edgeless_api::function_instance::InstanceId),
    // 0: node_id, pid
    Resource(edgeless_api::function_instance::InstanceId),
}

impl Pid {
    fn instance_id(&self) -> edgeless_api::function_instance::InstanceId {
        match self {
            Self::Function(id) => *id,
            Self::Resource(id) => *id,
        }
    }
}

pub(crate) struct OrchestratorTask {
    receiver: futures::channel::mpsc::UnboundedReceiver<crate::orchestrator::OrchestratorRequest>,
    nodes: std::collections::HashMap<uuid::Uuid, crate::client_desc::ClientDesc>,
    // known resources providers as advertised by the nodes upon registration
    // key: provider_id
    resource_providers: std::collections::HashMap<String, crate::resource_provider::ResourceProvider>,
    proxy: std::sync::Arc<tokio::sync::Mutex<dyn super::proxy::Proxy>>,
    subscriber_sender: futures::channel::mpsc::UnboundedSender<super::domain_subscriber::DomainSubscriberRequest>,
    orchestration_logic: crate::orchestration_logic::OrchestrationLogic,
    rng: rand::rngs::StdRng,
    // instances that the orchestrator promises to keep active
    // key: lid
    active_instances: std::collections::HashMap<uuid::Uuid, crate::active_instance::ActiveInstance>,
    active_instances_changed: bool,
    // active patches to which the orchestrator commits
    // key:   lid (origin function)
    // value: map of:
    //        key:   channel output name
    //        value: lid (target function)
    dependency_graph: std::collections::HashMap<uuid::Uuid, std::collections::HashMap<String, uuid::Uuid>>,
    dependency_graph_changed: bool,
    // Intelligent strategy: calibrated agent classes and policy parameters
    intelligent: crate::intelligent::Params,
    // Intelligent strategy: when each agent (workflow) was first placed, so
    // that the growth of its conversation state can be accounted for
    agent_since: std::collections::HashMap<String, std::time::Instant>,
}

impl OrchestratorTask {
    pub async fn new(
        receiver: futures::channel::mpsc::UnboundedReceiver<crate::orchestrator::OrchestratorRequest>,
        orchestrator_settings: crate::EdgelessOrcBaselineSettings,
        proxy: std::sync::Arc<tokio::sync::Mutex<dyn super::proxy::Proxy>>,
        subscriber_sender: futures::channel::mpsc::UnboundedSender<super::domain_subscriber::DomainSubscriberRequest>,
    ) -> Self {
        Self {
            receiver,
            nodes: std::collections::HashMap::new(),
            resource_providers: std::collections::HashMap::new(),
            proxy,
            subscriber_sender,
            orchestration_logic: crate::orchestration_logic::OrchestrationLogic::new(orchestrator_settings.orchestration_strategy),
            rng: rand::rngs::StdRng::from_entropy(),
            active_instances: std::collections::HashMap::new(),
            active_instances_changed: false,
            dependency_graph: std::collections::HashMap::new(),
            dependency_graph_changed: false,
            intelligent: {
                let p = crate::intelligent::Params::from_env();
                log::info!("Intelligent placement parameters: {:?}", p);
                p
            },
            agent_since: std::collections::HashMap::new(),
        }
    }

    // Main orchestration loop.
    pub async fn run(&mut self) {
        self.update_domain().await;
        while let Some(req) = self.receiver.next().await {
            match req {
                crate::orchestrator::OrchestratorRequest::StartFunction(spawn_req, reply_channel) => {
                    log::debug!("Orchestrator StartFunction {}", spawn_req.spec.to_short_string());
                    let res = self.start_function(&spawn_req).await;
                    if let Err(err) = reply_channel.send(res) {
                        log::error!("Orchestrator channel error in SPAWN: {:?}", err);
                    }
                }
                crate::orchestrator::OrchestratorRequest::StopFunction(lid) => {
                    log::debug!("Orchestrator StopFunction {:?}", lid);
                    self.stop_function_lid(lid).await;
                }
                crate::orchestrator::OrchestratorRequest::StartResource(start_req, reply_channel) => {
                    log::debug!("Orchestrator StartResource {:?}", &start_req);
                    let res = self.start_resource(start_req.clone(), uuid::Uuid::new_v4()).await;
                    if let Err(err) = reply_channel.send(res) {
                        log::error!("Orchestrator channel error in STARTRESOURCE: {:?}", err);
                    }
                }
                crate::orchestrator::OrchestratorRequest::StopResource(lid) => {
                    log::debug!("Orchestrator StopResource {:?}", lid);
                    self.stop_resource_lid(lid).await;
                }
                crate::orchestrator::OrchestratorRequest::Patch(update) => {
                    log::debug!("Orchestrator Patch {:?}", update);
                    self.patch(update).await;
                }
                crate::orchestrator::OrchestratorRequest::AddNode(node_id, mut client_desc, resource_providers) => {
                    log::debug!("Orchestrator AddNode {}", client_desc.to_string_short());
                    let _ = client_desc.api.node_management_api().reset().await;
                    self.add_node(node_id, client_desc, resource_providers).await;
                    self.update_domain().await;
                    self.refresh().await;
                }
                crate::orchestrator::OrchestratorRequest::DelNode(node_id) => {
                    log::debug!("Orchestrator DelNode {:?}", node_id);
                    self.del_node(node_id).await;
                    self.update_domain().await;
                    self.refresh().await;
                }
                crate::orchestrator::OrchestratorRequest::Refresh(reply_sender) => {
                    log::debug!("Orchestrator Refresh");
                    self.refresh().await;
                    let _ = reply_sender.send(());
                }
                crate::orchestrator::OrchestratorRequest::Reset() => {
                    log::debug!("Orchestrator Reset");
                    self.reset().await;
                }
            }
        }
    }

    fn lid_to_pid(&self, lid: &edgeless_api::function_instance::ComponentId) -> Vec<Pid> {
        match self.active_instances.get(lid) {
            Some(active_instance) => match active_instance {
                crate::active_instance::ActiveInstance::Function(_req, instances) => instances
                    .iter()
                    .map(|x| {
                        Pid::Function(edgeless_api::function_instance::InstanceId {
                            node_id: x.node_id,
                            function_id: x.function_id,
                        })
                    })
                    .collect(),
                crate::active_instance::ActiveInstance::Resource(_req, instance) => {
                    vec![Pid::Resource(edgeless_api::function_instance::InstanceId {
                        node_id: instance.node_id,
                        function_id: instance.function_id,
                    })]
                }
            },
            None => vec![],
        }
    }

    /// Deploy an instance to a new set of targets, if possible. No repatching.
    ///
    /// If the component cannot be migrate to the target, then the current
    /// component instances is not stopped.
    ///
    /// If the component is already allocated precisely on the same targets
    /// the nothing happens.
    ///
    /// * `lid` - The LID of the function/resource to be migrated.
    /// * `targets` - The set of nodes to which the instance has to be migrated.
    ///
    /// * Return the id of the node to which this instance has been migrated,
    ///   in case of success.
    async fn migrate(
        &mut self,
        lid: &edgeless_api::function_instance::ComponentId,
        targets: &Vec<edgeless_api::function_instance::NodeId>,
    ) -> anyhow::Result<uuid::Uuid> {
        // Retrieve the origin logical IDs and:
        // - if it's a function: the spawn request
        // - if it's a resource: the specification
        // One or the other must be set to some value.
        let (spawn_req, resource_req, origin_instances) = match self.active_instances.get(lid) {
            Some(active_instance) => match active_instance {
                crate::active_instance::ActiveInstance::Function(spawn_req, origin_instances) => {
                    (Some(spawn_req.clone()), None, origin_instances.clone())
                }
                crate::active_instance::ActiveInstance::Resource(resource_spec, origin_lid) => (None, Some(resource_spec.clone()), vec![*origin_lid]),
            },
            None => {
                anyhow::bail!("Intent to migrate component LID {} that is not active: ignored", lid);
            }
        };

        assert!(spawn_req.is_some() ^ resource_req.is_some());

        // Return immediately if the migration is requested to precisely the
        // set of nodes to which the instance is already assigned.
        let target_node_ids: std::collections::HashSet<&uuid::Uuid> = std::collections::HashSet::from_iter(targets.iter());
        let origin_node_ids: std::collections::HashSet<&uuid::Uuid> =
            std::collections::HashSet::from_iter(origin_instances.iter().map(|x| &x.node_id));
        anyhow::ensure!(target_node_ids != origin_node_ids, "instance already running on the migration target(s)");

        // Do the migration of the function or resource.
        if let Some(spawn_req) = spawn_req {
            // Filter out the unfeasible targets.
            let target_node_ids = self.orchestration_logic.feasible_nodes(&spawn_req, targets);

            // Select one feasible target as the candidate one.
            let target = target_node_ids.first();
            let mut to_be_started = vec![];
            if let Some(target) = target {
                if target_node_ids.len() > 1 {
                    log::warn!(
                        "Currently supporting only a single target node per component: choosing {}, the others will be ignored",
                        target
                    );
                }
                to_be_started.push((spawn_req.clone(), *target));
            } else {
                anyhow::bail!("No (valid) target found for the migration of function LID {}", lid);
            }

            // Stop all the function instances associated with this LID.
            for origin_instance in &origin_instances {
                self.stop_function(origin_instance).await;
            }

            // Remove the association of the component with origin instances.
            // If the start below fails, then the function instance will remain
            // associated with no instances.
            if let Some(crate::active_instance::ActiveInstance::Function(_spawn_req, origin_instances)) = self.active_instances.get_mut(lid) {
                origin_instances.clear();
            }
            self.active_instances_changed = true;

            // Start the new function instances.
            assert_eq!(1, to_be_started.len());
            for (spawn_request, node_id) in to_be_started {
                if let Err(err) = self.start_function_in_node(&spawn_request, lid, &node_id).await {
                    // TODO: if migration to multiple instances is supported,
                    // then we should choose how to consider the case of a
                    // function start failing while others succeed:
                    // - if this is considered a failure, then the function
                    // instances already started should be stopped (rollback)
                    // - otherwise, an Ok must be returned instead of an Err
                    anyhow::bail!("Error when migrating function LID {} to node_id {}: {}", lid, node_id, err);
                }
            }
            Ok(*target.expect("impossible: the target node must have a value"))
        } else if let Some(resource_req) = resource_req {
            assert!(origin_instances.len() <= 1);

            // Try to allocate the resource on the given node.
            if let Some(target_node_id) = targets.first() {
                if self.is_node_feasible_for_resource(&resource_req, target_node_id) {
                    // Stop the resource instances associated with this LID, if any.
                    for origin_lid in &origin_instances {
                        self.stop_resource(origin_lid).await;
                    }

                    // Remove the association of the component with origin instances.
                    // If the start below fails, then the function instance will remain
                    // associated with no instances.
                    if let Some(crate::active_instance::ActiveInstance::Resource(_resource_req, origin_instance)) = self.active_instances.get_mut(lid)
                    {
                        *origin_instance = edgeless_api::function_instance::InstanceId::none();
                    }
                    self.active_instances_changed = true;

                    match self.start_resource_in_node(resource_req, lid, target_node_id).await {
                        Err(err) => {
                            anyhow::bail!("Error when migrating resource LID {} to node_id {}: {}", lid, target_node_id, err);
                        }
                        _ => Ok(*target_node_id),
                    }
                } else {
                    anyhow::bail!(
                        "Request to migrate resource '{}' to node_id '{}', which does not have matching resource providers",
                        lid,
                        target_node_id
                    );
                }
            } else {
                anyhow::bail!("Request to migrate resource '{}' to a null target", lid);
            }
        } else {
            panic!("the impossible happened, this branch should never be reached")
        }
    }

    /// Apply patches on node's run-time agents.
    ///
    /// * `origin_lids` - The logical resource identifiers for which patches
    ///   must be applied.
    async fn apply_patches(&mut self, origin_lids: Vec<edgeless_api::function_instance::ComponentId>) {
        for origin_lid in origin_lids.iter() {
            let logical_output_mapping = match self.dependency_graph.get(origin_lid) {
                Some(x) => x,
                None => continue,
            };

            // Transform logical identifiers (LIDs) into internal ones (PIDs).
            for source in self.lid_to_pid(origin_lid) {
                let mut physical_output_mapping = std::collections::HashMap::new();
                for (channel, target_lid) in logical_output_mapping {
                    for target in self.lid_to_pid(target_lid) {
                        // [TODO] Issue#96 The output_mapping structure
                        // should be changed so that multiple
                        // values are possible (with weights), and
                        // this change must be applied to runners,
                        // as well. For now, we just keep
                        // overwriting the same entry.
                        physical_output_mapping.insert(channel.clone(), target.instance_id());
                    }
                }

                // Notify the new mapping to the node / resource.
                match source {
                    Pid::Function(instance_id) => match self.nodes.get_mut(&instance_id.node_id) {
                        Some(client_desc) => match client_desc
                            .api
                            .function_instance_api()
                            .patch(edgeless_api::common::PatchRequest {
                                function_id: instance_id.function_id,
                                output_mapping: physical_output_mapping,
                            })
                            .await
                        {
                            Ok(_) => {
                                log::info!("Patched node_id {} pid {}", instance_id.node_id, instance_id.function_id);
                            }
                            Err(err) => {
                                log::error!(
                                    "Error when patching node_id {} pid {}: {}",
                                    instance_id.node_id,
                                    instance_id.function_id,
                                    err
                                );
                            }
                        },
                        None => {
                            log::error!("Cannot patch unknown node_id {}", instance_id.node_id);
                        }
                    },
                    Pid::Resource(instance_id) => match self.nodes.get_mut(&instance_id.node_id) {
                        Some(client_desc) => match client_desc
                            .api
                            .resource_configuration_api()
                            .patch(edgeless_api::common::PatchRequest {
                                function_id: instance_id.function_id,
                                output_mapping: physical_output_mapping,
                            })
                            .await
                        {
                            Ok(_) => {
                                log::info!("Patched provider node_id {} pid {}", instance_id.node_id, instance_id.function_id);
                            }
                            Err(err) => {
                                log::error!(
                                    "Error when patching provider node_id {} pid {}: {}",
                                    instance_id.node_id,
                                    instance_id.function_id,
                                    err
                                );
                            }
                        },
                        None => {
                            log::error!("Cannot patch unknown provider node_id {}", instance_id.node_id);
                        }
                    },
                };
            }
        }
    }

    /// Create a new resource instance on a random provider.
    ///
    /// If the operation fails, then active_instances is not
    /// updated, i.e., it is as if the request to create the
    /// resource has never been issued.
    ///
    /// * `resource_req` - The specifications of the resource.
    /// * `lid` - The logical identifier of the resource.
    async fn start_resource(
        &mut self,
        resource_req: edgeless_api::resource_configuration::ResourceInstanceSpecification,
        lid: uuid::Uuid,
    ) -> Result<edgeless_api::common::StartComponentResponse<uuid::Uuid>, anyhow::Error> {
        // Find all resource providers that can start this resource.
        let matching_providers = self.feasible_providers(&resource_req);

        // A sticky group that is already anchored is a HARD constraint and is
        // applied before any strategy: the resource may only go to an anchor
        // node that also offers the required provider, or the deployment fails.
        let workflow_id = Self::workflow_id_of_resource(&resource_req);
        let sticky_group = Self::sticky_group_of_resource(&resource_req);
        let sticky_nodes: Option<Vec<uuid::Uuid>> = match (&workflow_id, &sticky_group) {
            (Some(wf), Some(group)) => {
                let anchors = self.sticky_group_nodes(wf, group);
                if anchors.is_empty() { None } else { Some(anchors) }
            }
            _ => None,
        };

        if let Some(anchors) = &sticky_nodes {
            let mut provider_nodes: Vec<uuid::Uuid> = matching_providers
                .iter()
                .filter_map(|p| self.resource_providers.get(p).map(|rp| rp.node_id))
                .collect();
            provider_nodes.sort();
            provider_nodes.dedup();

            return match self.orchestration_logic.next_resource_sticky(&provider_nodes, anchors) {
                Some(node_id) => {
                    log::info!(
                        "Placement: resource {} -> node {} (workflow {}, sticky '{}' anchored on {} node(s))",
                        resource_req.class_type,
                        node_id,
                        workflow_id.clone().unwrap_or_else(|| "?".to_string()),
                        sticky_group.clone().unwrap_or_default(),
                        anchors.len()
                    );
                    match matching_providers
                        .iter()
                        .find(|p| self.resource_providers.get(*p).map(|rp| rp.node_id) == Some(node_id))
                        .cloned()
                    {
                        Some(_provider_id) => self.start_resource_in_node(resource_req, &lid, &node_id).await,
                        None => Ok(edgeless_api::common::StartComponentResponse::ResponseError(
                            edgeless_api::common::ResponseError {
                                summary: "sticky constraint violated".to_string(),
                                detail: Some(format!("no provider found on anchor node {}", node_id)),
                            },
                        )),
                    }
                }
                None => Ok(edgeless_api::common::StartComponentResponse::ResponseError(
                    edgeless_api::common::ResponseError {
                        summary: "sticky constraint violated".to_string(),
                        detail: Some(format!(
                            "resource '{}' of workflow {} carries sticky='{}', whose other components are \
                             already deployed on node(s) {:?}; none of them offers a '{}' provider. \
                             Deployment refused (the constraint is not a preference).",
                            resource_req.class_type,
                            workflow_id.unwrap_or_else(|| "?".to_string()),
                            sticky_group.unwrap_or_default(),
                            anchors,
                            resource_req.class_type
                        )),
                    },
                )),
            };
        }

        // Intelligent strategy: an agent's LLM resource goes where the agent
        // was placed (the decision was taken with its function), or is placed
        // now by the predictive rule if the function has not been placed yet;
        // any other component follows its workflow when a provider is there.
        if self.orchestration_logic.is_agent_aware() {
            if let Some(node_id) = self.intelligent_resource_node(&resource_req, &matching_providers) {
                log::info!(
                    "Placement: resource {} -> node {} (workflow {}, intelligent)",
                    resource_req.class_type,
                    node_id,
                    Self::workflow_id_of_resource(&resource_req).unwrap_or_else(|| "?".to_string())
                );
                return self.start_resource_in_node(resource_req, &lid, &node_id).await;
            }
        }

        // No sticky constraint (or the group is not yet anchored): fall back to
        // the configured strategy. Under RandomNode, prefer a node that already
        // hosts another component of the same workflow (co-location), falling
        // back to a random capable node. CapacityWeightedRandom samples
        // provider nodes by CAP capacity; other strategies choose uniformly.
        let chosen_provider: Option<String> = if self.orchestration_logic.is_capacity_weighted_random() {
            let mut provider_nodes: Vec<uuid::Uuid> = matching_providers
                .iter()
                .filter_map(|p| self.resource_providers.get(p).map(|rp| rp.node_id))
                .collect();
            provider_nodes.sort();
            provider_nodes.dedup();
            self.orchestration_logic
                .next_resource_capacity_weighted_random(&provider_nodes)
                .and_then(|node_id| {
                    matching_providers
                        .iter()
                        .find(|p| self.resource_providers.get(*p).map(|rp| rp.node_id) == Some(node_id))
                        .cloned()
                })
        } else if self.orchestration_logic.is_random_node() {
            let same_workflow_nodes = match Self::workflow_id_of_resource(&resource_req) {
                Some(wf) => self.same_workflow_nodes(&wf),
                None => vec![],
            };
            let mut provider_nodes: Vec<uuid::Uuid> = matching_providers
                .iter()
                .filter_map(|p| self.resource_providers.get(p).map(|rp| rp.node_id))
                .collect();
            provider_nodes.sort();
            provider_nodes.dedup();
            let chosen_node = self
                .orchestration_logic
                .next_resource_random_node(&provider_nodes, &same_workflow_nodes);
            match chosen_node {
                Some(node_id) => {
                    log::info!(
                        "Placement: resource {} -> node {} (workflow {}, same-workflow nodes: {})",
                        resource_req.class_type,
                        node_id,
                        Self::workflow_id_of_resource(&resource_req).unwrap_or_else(|| "?".to_string()),
                        same_workflow_nodes.len()
                    );
                    matching_providers
                        .iter()
                        .find(|p| self.resource_providers.get(*p).map(|rp| rp.node_id) == Some(node_id))
                        .cloned()
                }
                None => None,
            }
        } else {
            matching_providers.choose(&mut self.rng).cloned()
        };

        match chosen_provider {
            Some(provider_id) => {
                let resource_provider = self.resource_providers.get(&provider_id).unwrap();
                let node_id = resource_provider.node_id;
                self.start_resource_in_node(resource_req, &lid, &node_id).await
            }
            None => Ok(edgeless_api::common::StartComponentResponse::ResponseError(
                edgeless_api::common::ResponseError {
                    summary: "class type not found".to_string(),
                    detail: Some(format!("class_type: {}", resource_req.class_type)),
                },
            )),
        }
    }

    /// Return the list of resource providers that are feasible for the given
    /// resource specification.
    fn feasible_providers(&self, resource_req: &edgeless_api::resource_configuration::ResourceInstanceSpecification) -> Vec<String> {
        // Special case for portal resources: always select that for the
        // domain specified in the configuration.
        if resource_req.class_type == "portal" && Some(&String::from("portal")) == resource_req.configuration.get("domain") {
            if let Some(domain_name) = resource_req.configuration.get("domain_name") {
                let resource_name = format!("portal-{domain_name}");
                if let Some(provider_id) = self.resource_providers.keys().find(|provider_id| **provider_id == resource_name) {
                    return vec![provider_id.to_string()];
                }
            }
            return vec![];
        }

        let cordoned_nodes = self
            .nodes
            .iter()
            .filter_map(|(node_id, desc)| if desc.cordoned { Some(*node_id) } else { None })
            .collect::<std::collections::HashSet<edgeless_api::function_instance::NodeId>>();
        self.resource_providers
            .iter()
            .filter_map(|(provider_id, provider)| {
                let capabilities = &self.nodes.get(&provider.node_id).unwrap().capabilities;
                let deployment_requirements = crate::deployment_requirements::DeploymentRequirements::from_annotations(&resource_req.configuration);
                if provider.class_type == resource_req.class_type
                    && !cordoned_nodes.contains(&provider.node_id)
                    && deployment_requirements.is_feasible(&provider.node_id, capabilities, &std::collections::HashSet::default())
                {
                    Some(provider_id.clone())
                } else {
                    None
                }
            })
            .collect::<Vec<String>>()
    }

    // Return true if the given resource can be created on this node.
    fn is_node_feasible_for_resource(
        &self,
        resource_req: &edgeless_api::resource_configuration::ResourceInstanceSpecification,
        node_id: &edgeless_api::function_instance::NodeId,
    ) -> bool {
        if let Some(desc) = self.nodes.get(node_id)
            && desc.cordoned
        {
            return false;
        }
        let capabilities = &self.nodes.get(node_id).unwrap().capabilities;
        if !crate::deployment_requirements::DeploymentRequirements::from_annotations(&resource_req.configuration).is_feasible(
            node_id,
            capabilities,
            &std::collections::HashSet::default(),
        ) {
            return false;
        }
        for provider in self.resource_providers.values() {
            if resource_req.class_type == provider.class_type && *node_id == provider.node_id {
                return true;
            }
        }
        false
    }

    /// Select the node to which to deploy a given function instance.
    ///
    /// Orchestration step: select the node to spawn this
    /// function instance by using the orchestration logic.
    /// Orchestration strategy can also be changed during
    /// runtime.
    ///
    /// * `spawn_req` - The specifications of the function.
    /// * `orchestration_logic` - The orchestration logic configured at run-time.
    fn select_node(
        &mut self,
        spawn_req: &edgeless_api::function_instance::SpawnFunctionRequest,
    ) -> anyhow::Result<edgeless_api::function_instance::NodeId> {
        let workflow_id = Self::workflow_id_of_function(spawn_req);
        let sticky_group = Self::sticky_group_of_function(spawn_req);

        // Nodes already hosting another component of the same workflow,
        // used by the RandomNode strategy for co-location (a preference).
        let same_workflow_nodes = match &workflow_id {
            Some(wf) => self.same_workflow_nodes(wf),
            None => vec![],
        };

        // Nodes already hosting another component of the same STICKY GROUP.
        // Unlike the above this is a hard constraint: see sticky_group_nodes().
        let sticky_nodes: Option<Vec<uuid::Uuid>> = match (&workflow_id, &sticky_group) {
            (Some(wf), Some(group)) => {
                let anchors = self.sticky_group_nodes(wf, group);
                if anchors.is_empty() { None } else { Some(anchors) }
            }
            _ => None,
        };

        // CapacityWeightedRandom must use CAP's eligible-node set for
        // functions: the function must be feasible and the node must offer
        // the configured LLM provider. This excludes compute-only nodes such
        // as mohamed-1 from agent placement. Keep sticky anchors as hard limits.
        if self.orchestration_logic.is_capacity_weighted_random() {
            let all: Vec<uuid::Uuid> = self.nodes.keys().cloned().collect();
            let llm = self.llm_nodes();
            let mut allowed: Vec<uuid::Uuid> = self
                .orchestration_logic
                .feasible_nodes(spawn_req, &all)
                .into_iter()
                .filter(|node| llm.contains(node))
                .collect();
            if let Some(anchors) = &sticky_nodes {
                allowed.retain(|node| anchors.contains(node));
            }
            if let Some(node_id) = self.orchestration_logic.next_capacity_weighted_random_from(&allowed) {
                log::info!(
                    "Placement: function {} -> node {} (workflow {}, capacity-weighted-random, Ollama-provider eligible: {}/{})",
                    spawn_req.spec.to_short_string(),
                    node_id,
                    workflow_id.clone().unwrap_or_else(|| "?".to_string()),
                    allowed.len(),
                    llm.len()
                );
                return Ok(node_id);
            }
            return Err(anyhow::anyhow!(
                "no feasible Ollama-provider node for function {} under CapacityWeightedRandom",
                spawn_req.spec.to_short_string()
            ));
        }

        // Intelligent strategy: a function that declares an agent class is
        // placed by the predictive rule, on a node that can also host its LLM
        // resource, so that the resource can follow it. Sticky anchors, when
        // present, restrict the candidates as for every other strategy. If no
        // such node exists the configured fallback below applies.
        if self.orchestration_logic.is_agent_aware() {
            let profile = self.intelligent.profile_from(&spawn_req.annotations);
            if let (Some(wf), Some(prof)) = (workflow_id.clone(), profile) {
                let all: Vec<uuid::Uuid> = self.nodes.keys().cloned().collect();
                let llm = self.llm_nodes();
                let mut allowed: Vec<uuid::Uuid> = self
                    .orchestration_logic
                    .feasible_nodes(spawn_req, &all)
                    .into_iter()
                    .filter(|n| llm.contains(n))
                    .collect();
                if let Some(anchors) = &sticky_nodes {
                    allowed.retain(|n| anchors.contains(n));
                }
                if !allowed.is_empty() {
                    let what = format!("function {}", spawn_req.spec.to_short_string());
                    if let Some(node_id) = self.intelligent_pick(&wf, prof, allowed, &what) {
                        return Ok(node_id);
                    }
                }
            }
        }

        match self.orchestration_logic.next(spawn_req, &same_workflow_nodes, sticky_nodes.as_deref()) {
            Some(node_id) => {
                log::info!(
                    "Placement: function {} -> node {} (workflow {}, same-workflow nodes: {}{})",
                    spawn_req.spec.to_short_string(),
                    node_id,
                    workflow_id.clone().unwrap_or_else(|| "?".to_string()),
                    same_workflow_nodes.len(),
                    match &sticky_group {
                        Some(g) => format!(", sticky '{}' anchored on {}", g,
                                           sticky_nodes.as_ref().map_or(0, |v| v.len())),
                        None => String::new(),
                    }
                );
                Ok(node_id)
            }
            None => match (&sticky_group, &sticky_nodes) {
                (Some(group), Some(anchors)) => Err(anyhow::anyhow!(
                    "sticky constraint violated: component '{}' of workflow {} carries sticky='{}', \
                     whose other components are already deployed on node(s) {:?}; none of them can \
                     host this component. Deployment refused (the constraint is not a preference).",
                    spawn_req.spec.to_short_string(),
                    workflow_id.unwrap_or_else(|| "?".to_string()),
                    group,
                    anchors
                )),
                _ => Err(anyhow::anyhow!("no valid node found")),
            },
        }
    }

    /// Sticky group of a function, from the `sticky` annotation.
    ///
    /// Components of the same workflow carrying the same value MUST be placed
    /// on one node. Components with no `sticky` annotation are unconstrained.
    /// The value is an arbitrary label, so a workflow can define several
    /// independent groups (e.g. `sticky=llm_side` on the function and the LLM
    /// resource, `sticky=io_side` on ingress and poster).
    fn sticky_group_of_function(spawn_req: &edgeless_api::function_instance::SpawnFunctionRequest) -> Option<String> {
        spawn_req.annotations.get("sticky").filter(|s| !s.is_empty()).cloned()
    }

    /// Sticky group of a resource, from the `sticky` configuration key.
    fn sticky_group_of_resource(resource_req: &edgeless_api::resource_configuration::ResourceInstanceSpecification) -> Option<String> {
        resource_req.configuration.get("sticky").filter(|s| !s.is_empty()).cloned()
    }

    /// Nodes that already host a component of the given workflow belonging to
    /// the given sticky group. Empty means the group is not yet anchored, so
    /// this component is free to be placed anywhere feasible and becomes the
    /// anchor for the ones that follow.
    fn sticky_group_nodes(&self, workflow_id: &str, group: &str) -> Vec<uuid::Uuid> {
        let mut nodes = vec![];
        for instance in self.active_instances.values() {
            match instance {
                crate::active_instance::ActiveInstance::Function(req, instances) => {
                    if Self::workflow_id_of_function(req).as_deref() == Some(workflow_id)
                        && Self::sticky_group_of_function(req).as_deref() == Some(group)
                    {
                        nodes.extend(instances.iter().map(|i| i.node_id));
                    }
                }
                crate::active_instance::ActiveInstance::Resource(req, instance) => {
                    if !instance.is_none()
                        && Self::workflow_id_of_resource(req).as_deref() == Some(workflow_id)
                        && Self::sticky_group_of_resource(req).as_deref() == Some(group)
                    {
                        nodes.push(instance.node_id);
                    }
                }
            }
        }
        nodes.sort();
        nodes.dedup();
        nodes
    }

    /// Workflow to which a function belongs (empty id = unknown).
    fn workflow_id_of_function(spawn_req: &edgeless_api::function_instance::SpawnFunctionRequest) -> Option<String> {
        if spawn_req.workflow_id.is_empty() {
            None
        } else {
            Some(spawn_req.workflow_id.clone())
        }
    }

    /// Workflow to which a resource belongs (empty id = unknown).
    fn workflow_id_of_resource(resource_req: &edgeless_api::resource_configuration::ResourceInstanceSpecification) -> Option<String> {
        if resource_req.workflow_id.is_empty() {
            None
        } else {
            Some(resource_req.workflow_id.clone())
        }
    }

    // ======================================================================
    // Intelligent strategy (see intelligent.rs for the model and the rule)
    // ======================================================================

    /// Nodes that offer the LLM resource class and are not cordoned.
    fn llm_nodes(&self) -> Vec<uuid::Uuid> {
        let llm = &self.intelligent.llm_class_type;
        let mut v: Vec<uuid::Uuid> = self
            .resource_providers
            .values()
            .filter(|rp| &rp.class_type == llm)
            .filter(|rp| self.nodes.get(&rp.node_id).map_or(false, |d| !d.cordoned))
            .map(|rp| rp.node_id)
            .collect();
        v.sort();
        v.dedup();
        v
    }

    /// Every active agent, as workflow -> (node, declared profile).
    ///
    /// An agent's node is where its LLM resource runs, since that is the node
    /// whose inference slot it loads; until the resource is placed, the node of
    /// its function stands in for it. The profile comes from whichever of the
    /// workflow's components declares one (the driver stamps `agent_class` on
    /// all of them).
    fn agent_anchors(&self) -> std::collections::HashMap<String, (uuid::Uuid, crate::intelligent::AgentProfile)> {
        let llm = &self.intelligent.llm_class_type;
        let mut node_of: std::collections::HashMap<String, (uuid::Uuid, u8)> = std::collections::HashMap::new();
        let mut profile_of: std::collections::HashMap<String, crate::intelligent::AgentProfile> = std::collections::HashMap::new();
        for inst in self.active_instances.values() {
            let (wf, prof, node, prio) = match inst {
                crate::active_instance::ActiveInstance::Function(req, instances) => {
                    let node = match instances.first() {
                        Some(i) => i.node_id,
                        None => continue,
                    };
                    (Self::workflow_id_of_function(req), self.intelligent.profile_from(&req.annotations), node, 1u8)
                }
                crate::active_instance::ActiveInstance::Resource(req, instance) => {
                    if instance.is_none() {
                        continue;
                    }
                    let prio = if &req.class_type == llm { 2u8 } else { 0u8 };
                    (Self::workflow_id_of_resource(req), self.intelligent.profile_from(&req.configuration), instance.node_id, prio)
                }
            };
            let wf = match wf {
                Some(w) => w,
                None => continue,
            };
            if let Some(p) = prof {
                profile_of.entry(wf.clone()).or_insert(p);
            }
            if prio > 0 {
                let e = node_of.entry(wf).or_insert((node, prio));
                if prio > e.1 {
                    *e = (node, prio);
                }
            }
        }
        node_of
            .into_iter()
            .filter_map(|(wf, (node, _))| profile_of.get(&wf).map(|p| (wf.clone(), (node, *p))))
            .collect()
    }

    /// Candidates for the predictive rule: the allowed nodes with the agents
    /// already anchored on them (aged by the time since they were placed), and
    /// the largest predicted cycle time on the other nodes, which the decision
    /// cannot change but which bounds the campaign length.
    fn intelligent_candidates(
        &self,
        allowed: &[uuid::Uuid],
        exclude_wf: &str,
    ) -> (Vec<crate::intelligent::Candidate<uuid::Uuid>>, f64) {
        let mut per_node: std::collections::HashMap<uuid::Uuid, Vec<crate::intelligent::Agent>> =
            std::collections::HashMap::new();
        for (wf, (node, prof)) in self.agent_anchors() {
            if wf == exclude_wf {
                continue;
            }
            let age = self.agent_since.get(&wf).map(|t| t.elapsed().as_secs_f64()).unwrap_or(0.0);
            per_node.entry(node).or_default().push(prof.agent(age));
        }
        // A node's capacity is its `capacity=` label (measured throughput
        // relative to a full-speed node), 1.0 when unlabelled. cores x clock is
        // not used: the reported clock is a BogoMIPS value that differs between
        // identical Orins (729 vs 2201) and does not track inference speed.
        let mut candidates = vec![];
        for node in allowed {
            let labels = self.nodes.get(node).map(|d| d.capabilities.labels.clone()).unwrap_or_default();
            let capacity = crate::intelligent::label_f64(&labels, "capacity")
                .unwrap_or(1.0)
                .clamp(0.05, 1.0);
            candidates.push(crate::intelligent::Candidate {
                node: *node,
                agents: per_node.remove(node).unwrap_or_default(),
                static_power_mw: crate::intelligent::label_f64(&labels, "static_power_mw")
                    .unwrap_or(self.intelligent.default_static_power_mw),
                capacity,
                max_agents: crate::intelligent::label_f64(&labels, "max_agents").map(|v| v.max(0.0) as usize),
            });
        }
        let mut others: f64 = 0.0;
        for agents in per_node.values() {
            let p = crate::intelligent::predict(agents,self.intelligent.max_iterations);
            others = others.max(p.max_cycle_s);
        }
        (candidates, others)
    }

    /// Run the predictive rule for one agent and record when it was placed.
    fn intelligent_pick(
        &mut self,
        workflow_id: &str,
        profile: crate::intelligent::AgentProfile,
        mut allowed: Vec<uuid::Uuid>,
        what: &str,
    ) -> Option<uuid::Uuid> {
        allowed.sort();
        allowed.dedup();
        // forget agents whose workflow no longer has anything running
        let alive: std::collections::HashSet<String> = self.agent_anchors().into_keys().collect();
        self.agent_since.retain(|wf, _| alive.contains(wf) || wf == workflow_id);

        let (candidates, others) = self.intelligent_candidates(&allowed, workflow_id);
        // The agent-aware strategies share every input - declared class,
        // measured capacity, tie-breaks - and differ only in the cost function,
        // so that the evaluation isolates what each ingredient adds.
        // LL and CLL are the count-based rungs of the baseline ladder: they
        // read neither the class nor (LL) the capacity of the arriving agent.
        let arriving = profile.agent(0.0);
        let decision = if self.orchestration_logic.is_weighted_least_loaded() {
            crate::intelligent::choose_wll(&candidates, arriving, &self.intelligent)?
        } else if self.orchestration_logic.is_capacity_least_loaded() {
            crate::intelligent::choose_cll(&candidates, arriving, &self.intelligent)?
        } else {
            crate::intelligent::choose(&candidates, arriving, others, &self.intelligent)?
        };
        // Emit the prediction for the node actually selected, with stable IDs
        // that let analysis join it to the workflow's measured rounds.
        if let Some(candidate) = candidates.iter().find(|c| c.node == decision.node) {
            let mut placed_agents = candidate.agents.clone();
            placed_agents.push(arriving);
            let prediction = crate::intelligent::predict_on_with_params(
                &placed_agents, candidate.capacity, &self.intelligent,
            );
            let last = placed_agents.len().saturating_sub(1);
            let timestamp_unix = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|duration| duration.as_secs_f64()).unwrap_or_default();
            let class_name = self.intelligent.classes.iter()
                .find(|(_, p)| (p.service_s - profile.service_s).abs() < 1e-9
                    && (p.think_s - profile.think_s).abs() < 1e-9
                    && (p.service_cv - profile.service_cv).abs() < 1e-9)
                .map(|(name, _)| name.as_str()).unwrap_or("custom");
            let run_id = std::env::var("EDGELESS_RUN_ID").unwrap_or_else(|_| "unknown".to_string());
            log::info!(
                "CAP_SELECTED_PREDICTION timestamp_unix={:.6} run_id={} workflow_id={} population={} agent_class={} node_id={} service_demand_s={:.9} think_time_s={:.9} service_cv={:.9} predicted_response_s={:.9} predicted_queueing_s={:.9} predicted_cycle_s={:.9} predicted_class_throughput={:.12} predicted_total_throughput={:.12} server_occupancy={:.9} think_occupancy={:.9} predicted_inference_agents={:.9} predicted_thinking_agents={:.9} predicted_utilisation={:.9} converged={} iterations={} final_residual_s={:.12} equation_10_satisfied={}",
                timestamp_unix, run_id, workflow_id, prediction.population, class_name, decision.node,
                profile.effective_service(0.0), profile.think_s, profile.service_cv,
                prediction.response_s[last], prediction.queueing_s[last], prediction.cycle_s[last],
                prediction.throughput_per_s[last], prediction.total_throughput_per_s,
                prediction.server_occupancy[last], prediction.think_occupancy[last],
                prediction.inference_population, prediction.thinking_population, prediction.utilisation,
                prediction.converged, prediction.iterations, prediction.final_residual_s,
                prediction.equation_10_satisfied,
            );
        }
        self.agent_since.entry(workflow_id.to_string()).or_insert_with(std::time::Instant::now);
        eprintln!("CAP_VERSION=NEW_IMPLEMENTATION");
        log::info!(
            "Placement: {} -> node {} (workflow {}, {}: predicted max cycle {:.1} s, best {:.1} s, \
             delta slowdown {:.3}, own slowdown {:.2}, admissible {}/{})",
            what,
            decision.node,
            workflow_id,
            self.orchestration_logic.policy_label(),
            decision.predicted_max_cycle_s,
            decision.best_max_cycle_s,
            decision.delta_slowdown,
            decision.arriving_slowdown,
            decision.admissible,
            decision.considered
        );
        Some(decision.node)
    }

    /// Node for a resource under the Intelligent strategy, or None to fall back
    /// to the default (random provider).
    fn intelligent_resource_node(
        &mut self,
        resource_req: &edgeless_api::resource_configuration::ResourceInstanceSpecification,
        matching_providers: &[String],
    ) -> Option<uuid::Uuid> {
        let wf = Self::workflow_id_of_resource(resource_req)?;
        let mut provider_nodes: Vec<uuid::Uuid> = matching_providers
            .iter()
            .filter_map(|p| self.resource_providers.get(p).map(|rp| rp.node_id))
            .collect();
        provider_nodes.sort();
        provider_nodes.dedup();
        if provider_nodes.is_empty() {
            return None;
        }
        // 1. the agent was already placed with its function: follow it
        if let Some((node, _)) = self.agent_anchors().get(&wf) {
            if provider_nodes.contains(node) {
                return Some(*node);
            }
        }
        // 2. an agent's LLM resource placed before its function: decide now
        if resource_req.class_type == self.intelligent.llm_class_type {
            if let Some(prof) = self.intelligent.profile_from(&resource_req.configuration) {
                let what = format!("resource {}", resource_req.class_type);
                return self.intelligent_pick(&wf, prof, provider_nodes, &what);
            }
        }
        // 3. any other component: co-locate with its workflow when possible
        let same = self.same_workflow_nodes(&wf);
        provider_nodes.into_iter().find(|n| same.contains(n))
    }

    /// Nodes that currently host at least one component (function or
    /// resource) of the given workflow. Used by the RandomNode strategy.
    fn same_workflow_nodes(&self, workflow_id: &str) -> Vec<uuid::Uuid> {
        let mut nodes = vec![];
        for instance in self.active_instances.values() {
            match instance {
                crate::active_instance::ActiveInstance::Function(req, instances) => {
                    if Self::workflow_id_of_function(req).as_deref() == Some(workflow_id) {
                        nodes.extend(instances.iter().map(|i| i.node_id));
                    }
                }
                crate::active_instance::ActiveInstance::Resource(req, instance) => {
                    if !instance.is_none() && Self::workflow_id_of_resource(req).as_deref() == Some(workflow_id) {
                        nodes.push(instance.node_id);
                    }
                }
            }
        }
        nodes.sort();
        nodes.dedup();
        nodes
    }

    /// Start a new function instance on node assigned by orchestration's logic.
    async fn start_function(
        &mut self,
        spawn_req: &edgeless_api::function_instance::SpawnFunctionRequest,
    ) -> anyhow::Result<edgeless_api::common::StartComponentResponse<uuid::Uuid>> {
        // Create a new lid for this resource.
        let lid = uuid::Uuid::new_v4();

        // Select the target node.
        match self.select_node(spawn_req) {
            Ok(node_id) => {
                // Start the function instance.
                self.start_function_in_node(spawn_req, &lid, &node_id).await
            }
            Err(err) => Ok(edgeless_api::common::StartComponentResponse::ResponseError(
                edgeless_api::common::ResponseError {
                    summary: format!("Could not start function {}", spawn_req.spec.to_short_string()),
                    detail: Some(err.to_string()),
                },
            )),
        }
    }

    /// Stop an active function with a given logical identifier.
    async fn stop_function_lid(&mut self, lid: uuid::Uuid) {
        match self.active_instances.remove(&lid) {
            Some(active_instance) => {
                self.active_instances_changed = true;
                match active_instance {
                    crate::active_instance::ActiveInstance::Function(_req, instances) => {
                        // Stop all the instances of this function.
                        for instance_id in instances {
                            self.stop_function(&instance_id).await;
                        }
                    }
                    crate::active_instance::ActiveInstance::Resource(_, _) => {
                        log::error!("Request to stop a function but the lid is associated with a resource: lid {}", lid);
                    }
                };
                self.apply_patches(self.dependencies(&lid)).await;
                self.dependency_graph.remove(&lid);
                self.dependency_graph_changed = true;
            }
            None => {
                log::error!("Request to stop a function that is not known: lid {}", lid);
            }
        }
    }

    async fn patch(&mut self, update: edgeless_api::common::PatchRequest) {
        // Extract the lid identifiers for the origin and
        // target logical functions.
        let origin_lid = update.function_id;
        let output_mapping = update
            .output_mapping
            .iter()
            .map(|x| (x.0.clone(), x.1.function_id))
            .collect::<std::collections::HashMap<String, edgeless_api::function_instance::ComponentId>>();

        // Save the patch request into an internal data structure,
        // keeping track only of the lid for both origin
        // and target (logical) functions.
        self.dependency_graph.insert(origin_lid, output_mapping);
        self.dependency_graph_changed = true;

        // Apply the patch.
        self.apply_patches(vec![origin_lid]).await;
    }

    /// Start a new function instance on a specific node.
    ///
    /// If the operation fails, then active_instances is not
    /// updated, i.e., it is as if the request to start the
    /// function has never been issued.
    ///
    /// * `spawn_req` - The specifications of the function.
    /// * `lid` - The logical identifier of the function.
    /// * `node_id` - The node where to deploy the function instance.
    async fn start_function_in_node(
        &mut self,
        spawn_req: &edgeless_api::function_instance::SpawnFunctionRequest,
        lid: &uuid::Uuid,
        node_id: &edgeless_api::function_instance::NodeId,
    ) -> Result<edgeless_api::common::StartComponentResponse<uuid::Uuid>, anyhow::Error> {
        let mut fn_client = match self.nodes.get_mut(node_id) {
            Some(c) => c,
            None => panic!(
                "Invalid node_id {} selected by the orchestration logic when starting function instance lid {}",
                node_id, lid
            ),
        }
        .api
        .function_instance_api();

        log::debug!(
            "Orchestrator StartFunction {:?} lid {} at worker node with node_id {:?}",
            spawn_req,
            lid,
            node_id
        );

        // Finally try to spawn the function instance on the
        // selected client.
        // [TODO] Issue#96 We assume that one instance is spawned.
        match fn_client.start(spawn_req.clone()).await {
            Ok(res) => match res {
                edgeless_api::common::StartComponentResponse::ResponseError(err) => {
                    Err(anyhow::anyhow!("Could not start a function instance for lid {}: {}", lid, err))
                }
                edgeless_api::common::StartComponentResponse::InstanceId(id) => {
                    assert!(*node_id == id.node_id);
                    self.active_instances.insert(
                        *lid,
                        crate::active_instance::ActiveInstance::Function(
                            spawn_req.clone(),
                            vec![edgeless_api::function_instance::InstanceId {
                                node_id: *node_id,
                                function_id: id.function_id,
                            }],
                        ),
                    );
                    self.active_instances_changed = true;
                    log::info!("Spawned at node_id {}, LID {}, pid {}", node_id, &lid, id.function_id);

                    Ok(edgeless_api::common::StartComponentResponse::InstanceId(*lid))
                }
            },
            Err(err) => {
                log::error!("Unhandled: {}", err);
                Err(anyhow::anyhow!("Could not start a function instance for LID {}: {}", lid, err))
            }
        }
    }

    /// Start a new resource instance on a specific node/resource provider.
    ///
    /// If the operation fails, then active_instances is not
    /// updated, i.e., it is as if the request to start the
    /// resource has never been issued.
    ///
    /// * `resource_spec` - The specifications of the function.
    /// * `lid` - The logical identifier of the function.
    /// * `node_id` - The node hosting the given resource provider.
    async fn start_resource_in_node(
        &mut self,
        resource_req: edgeless_api::resource_configuration::ResourceInstanceSpecification,
        lid: &uuid::Uuid,
        node_id: &edgeless_api::function_instance::NodeId,
    ) -> Result<edgeless_api::common::StartComponentResponse<uuid::Uuid>, anyhow::Error> {
        let class_type = resource_req.class_type.clone();
        match self.nodes.get_mut(node_id) {
            Some(client) => match client.api.resource_configuration_api().start(resource_req.clone()).await {
                Ok(start_response) => match start_response {
                    edgeless_api::common::StartComponentResponse::InstanceId(instance_id) => {
                        self.active_instances.insert(
                            *lid,
                            crate::active_instance::ActiveInstance::Resource(
                                resource_req,
                                edgeless_api::function_instance::InstanceId {
                                    node_id: *node_id,
                                    function_id: instance_id.function_id,
                                },
                            ),
                        );
                        self.active_instances_changed = true;
                        log::info!(
                            "Started resource type {}, node_id {}, lid {}, pid {}",
                            class_type,
                            node_id,
                            &lid,
                            instance_id.function_id
                        );
                        Ok(edgeless_api::common::StartComponentResponse::InstanceId(*lid))
                    }
                    edgeless_api::common::StartComponentResponse::ResponseError(err) => {
                        Ok(edgeless_api::common::StartComponentResponse::ResponseError(err))
                    }
                },
                Err(err) => Ok(edgeless_api::common::StartComponentResponse::ResponseError(
                    edgeless_api::common::ResponseError {
                        summary: "could not start resource".to_string(),
                        detail: Some(format!("resource type {}, node_id {}, lid {}: {}", class_type, node_id, &lid, err)),
                    },
                )),
            },
            None => Err(anyhow::anyhow!("Resource client missing for node_id {}", node_id)),
        }
    }

    /// Stop a running function instance.
    ///
    /// * `instance_id` - The function instance to be stopped.
    async fn stop_function(&mut self, instance_id: &edgeless_api::function_instance::InstanceId) {
        match self.nodes.get_mut(&instance_id.node_id) {
            Some(client_desc) => match client_desc.api.function_instance_api().stop(*instance_id).await {
                Ok(_) => {
                    log::info!("Stopped function instance_id {}", instance_id)
                }
                Err(err) => {
                    log::error!("Unhandled stop function instance_id {}: {}", instance_id, err)
                }
            },
            None => log::error!(
                "Cannot stop function instance_id {} because there is no node associated with it",
                instance_id
            ),
        }
    }

    /// Stop an active resource by its logical identifier.
    ///
    /// * `lid` - The logical identier of the resource.
    async fn stop_resource_lid(&mut self, lid: uuid::Uuid) {
        match self.active_instances.remove(&lid) {
            Some(active_instance) => {
                self.active_instances_changed = true;
                match active_instance {
                    crate::active_instance::ActiveInstance::Function(_, _) => {
                        log::error!("Request to stop a resource but the LID is associated with a function: lid {}", lid);
                    }
                    crate::active_instance::ActiveInstance::Resource(_req, instance_id) => {
                        self.stop_resource(&instance_id).await;
                    }
                }
                self.apply_patches(self.dependencies(&lid)).await;
                self.dependency_graph.remove(&lid);
                self.dependency_graph_changed = true;
            }
            None => {
                log::error!("Request to stop a resource that is not known: LID {}", lid);
            }
        }
    }

    /// Stop a running resource instance.
    ///
    /// * `instance_id` - The resource instance to be stopped.
    async fn stop_resource(&mut self, instance_id: &edgeless_api::function_instance::InstanceId) {
        match self.nodes.get_mut(&instance_id.node_id) {
            Some(node_client) => match node_client.api.resource_configuration_api().stop(*instance_id).await {
                Ok(_) => {
                    log::info!("Stopped resource instance_id {}", instance_id)
                }
                Err(err) => {
                    log::error!("Unhandled stop resource instance_id {}: {}", instance_id, err)
                }
            },
            None => log::error!(
                "Cannot stop resource instance_id {} because there is no node associated with it",
                instance_id
            ),
        }
    }

    /// Return the list of lids that depend on the given one, according
    /// to the active patches.
    ///
    /// If we see the functions and output_mappings as a graph where:
    /// - there is a vertex for every function/resource,
    /// - there is an edge for every output_mapping between two functions/resources
    ///
    /// this function will return all the ingress vertices of the vertex
    /// identified by `lid`.
    fn dependencies(&self, lid: &uuid::Uuid) -> Vec<uuid::Uuid> {
        let mut dependencies = vec![];
        for (origin_lid, output_mapping) in self.dependency_graph.iter() {
            for (_output, target_lid) in output_mapping.iter() {
                if target_lid == lid {
                    dependencies.push(*origin_lid);
                    break;
                }
            }
        }
        dependencies
    }

    /// Return the aggregated capabilities of the nodes in the domain.
    fn domain_capabilities(&self) -> edgeless_api::domain_registration::DomainCapabilities {
        let mut ret = edgeless_api::domain_registration::DomainCapabilities::default();
        for client_desc in self.nodes.values() {
            let caps = &client_desc.capabilities;
            ret.num_nodes += 1;
            ret.num_cpus += caps.num_cpus;
            ret.num_cores += caps.num_cores;
            ret.mem_size += caps.mem_size;
            ret.labels.extend(caps.labels.iter().cloned());
            if caps.is_tee_running {
                ret.num_tee += 1;
            }
            if caps.has_tpm {
                ret.num_tpm += 1;
            }
            ret.runtimes.extend(caps.runtimes.iter().cloned());
            ret.disk_tot_space += caps.disk_tot_space;
            ret.num_gpus += caps.num_gpus;
            ret.mem_size_gpu += caps.mem_size_gpu;
        }
        for (provider_id, provider) in self.resource_providers.iter() {
            ret.resource_providers.insert(provider_id.clone());
            ret.resource_classes.insert(provider.class_type.clone());
        }
        ret
    }

    async fn add_node(
        &mut self,
        node_id: uuid::Uuid,
        client_desc: crate::client_desc::ClientDesc,
        resource_providers: Vec<edgeless_api::node_registration::ResourceProviderSpecification>,
    ) {
        // Create the resource configuration APIs.
        for resource in resource_providers {
            log::info!("New resource advertised by node {}: {}", node_id, resource);

            if self.resource_providers.contains_key(&resource.provider_id) {
                log::warn!(
                    "cannot add resource because another one exists with the same provider_id: {}",
                    resource.provider_id
                )
            } else {
                self.resource_providers.insert(
                    resource.provider_id.clone(),
                    crate::resource_provider::ResourceProvider {
                        class_type: resource.class_type.clone(),
                        node_id,
                        outputs: resource.outputs.clone(),
                    },
                );
            }
        }

        // Create the node's descriptor, with associated client.
        log::info!("New node ID {} {}", node_id, client_desc.to_string_short());

        let invocation_url = client_desc.invocation_url.clone();
        self.nodes.insert(node_id, client_desc);

        // Update all the peers, including the new node.
        let mut num_failures: u32 = 0;
        for (_node_id, client) in self.nodes.iter_mut() {
            if client
                .api
                .node_management_api()
                .update_peers(edgeless_api::node_management::UpdatePeersRequest::Add(node_id, invocation_url.clone()))
                .await
                .is_err()
            {
                num_failures += 1;
            }
        }

        // Update the new node by adding as peers all the existing nodes.
        let mut new_node_client = self
            .nodes
            .get_mut(&node_id)
            .expect("New node added just vanished")
            .api
            .node_management_api();
        for (other_node_id, client_desc) in self.nodes.iter_mut() {
            if other_node_id.eq(&node_id) {
                continue;
            }
            if new_node_client
                .update_peers(edgeless_api::node_management::UpdatePeersRequest::Add(
                    *other_node_id,
                    client_desc.invocation_url.clone(),
                ))
                .await
                .is_err()
            {
                num_failures += 1;
            }
        }

        if num_failures > 0 {
            log::error!(
                "There have been failures ({}) when updating the peers following the addition of node '{}', the data plane may not work properly",
                num_failures,
                node_id
            );
        }
    }

    async fn del_node(&mut self, node_id: uuid::Uuid) {
        // Remove the node from the map of clients.
        log::info!("Removing node '{}'", node_id);
        if self.nodes.remove(&node_id).is_none() {
            log::error!("Cannot delete non-existing node '{}'", node_id);
            return;
        }

        // Remove all the resource providers associated with the node removed.
        self.resource_providers.retain(|_k, v| v.node_id != node_id);

        // Update the peers of (still alive) nodes by
        // deleting the missing-in-action peer.
        for (_, client_desc) in self.nodes.iter_mut() {
            if let Err(err) = client_desc
                .api
                .node_management_api()
                .update_peers(edgeless_api::node_management::UpdatePeersRequest::Del(node_id))
                .await
            {
                log::error!("Unhandled: {}", err);
            }
        }

        // Remove the node from all the active instances.
        for (_origin_lid, instance) in self.active_instances.iter_mut() {
            match instance {
                crate::active_instance::ActiveInstance::Function(_start_req, instances) => {
                    instances.retain(|cur_node_id| node_id != cur_node_id.node_id);
                }
                crate::active_instance::ActiveInstance::Resource(_start_req, instance) => {
                    if instance.node_id == node_id {
                        *instance = edgeless_api::function_instance::InstanceId::none();
                    }
                }
            }
        }
    }

    async fn update_domain(&mut self) {
        // Notify the domain register of the updated capabilities.
        let new_domain_capabilities = self.domain_capabilities();
        let _ = self
            .subscriber_sender
            .send(super::domain_subscriber::DomainSubscriberRequest::Update(Box::new(
                new_domain_capabilities,
            )))
            .await;

        // Update the orchestration logic.
        self.orchestration_logic.update_nodes(&self.nodes, &self.resource_providers);

        // Update the proxy.
        let mut proxy = self.proxy.lock().await;
        proxy.update_nodes(&self.nodes);
        proxy.update_resource_providers(&self.resource_providers);
    }

    async fn refresh(&mut self) {
        //
        // Make sure that all active logical functions are assigned
        // to one instance: for all the function instances that
        // were running in disconnected nodes, create new function
        // instances on other nodes, if possible and there were no
        // other running function instances.
        //

        // List of LIDs that will have to be repatched
        // because of the allocation of new function instances
        // following node disconnection.
        let mut to_be_repatched = vec![]; // lid

        // Function instances that have to be created to make up for
        // the loss of those assigned to disconnected nodes.
        // key:   lid
        // value: function request
        let mut fun_to_be_created = std::collections::HashMap::new();

        // Resources that have to be created to make up for the
        // loss of those assigned to disconnected nodes.
        // key:   lid
        // value: resource specs
        let mut res_to_be_created = std::collections::HashMap::new();

        // List of lid that will have to be repatched.
        let mut active_instances_to_be_updated = vec![];

        // Find all the functions/resources affected.
        // Also attempt to start functions and resources that
        // are active but for which no active instance is present
        // (this happens because in the past a node with active
        // functions/resources has disappeared and it was not
        // possible to fix the situation immediately).
        for (origin_lid, instance) in self.active_instances.iter() {
            match instance {
                crate::active_instance::ActiveInstance::Function(start_req, instances) => {
                    let num_disconnected = instances.iter().filter(|x| !self.nodes.contains_key(&x.node_id)).count();
                    assert!(num_disconnected <= instances.len());
                    if instances.is_empty() || num_disconnected > 0 {
                        to_be_repatched.push(*origin_lid);
                        if instances.is_empty() || num_disconnected == instances.len() {
                            // If all the function instances
                            // disappared, then we must enforce the
                            // creation of (at least) a new
                            // function instance.
                            fun_to_be_created.insert(*origin_lid, start_req.clone());
                        } else {
                            // Otherwise, we just remove the
                            // disappeared function instances and
                            // let the others still alive handle
                            // the logical function.
                            active_instances_to_be_updated.push(*origin_lid);
                        }
                    }
                }
                crate::active_instance::ActiveInstance::Resource(start_req, instance) => {
                    if instance.is_none() || !self.nodes.contains_key(&instance.node_id) {
                        to_be_repatched.push(*origin_lid);
                        res_to_be_created.insert(*origin_lid, start_req.clone());
                    }
                }
            }
        }

        // Also schedule to repatch all the functions that
        // depend on the functions/resources modified.
        for (origin_lid, output_mapping) in self.dependency_graph.iter() {
            for (_output, target_lid) in output_mapping.iter() {
                if active_instances_to_be_updated.contains(target_lid)
                    || fun_to_be_created.contains_key(target_lid)
                    || res_to_be_created.contains_key(target_lid)
                {
                    to_be_repatched.push(*origin_lid);
                }
            }
        }

        // Update the active instances of logical functions
        // where at least one function instance went missing but
        // there are others that are still assigned and alive.
        for lid in active_instances_to_be_updated.iter() {
            match self.active_instances.get_mut(lid) {
                None => panic!("lid {} just disappeared", lid),
                Some(active_instance) => match active_instance {
                    crate::active_instance::ActiveInstance::Resource(_, _) => panic!("expecting a function, found a resource for lid {}", lid),
                    crate::active_instance::ActiveInstance::Function(_, instances) => {
                        instances.retain(|x| self.nodes.contains_key(&x.node_id));
                        self.active_instances_changed = true;
                    }
                },
            }
        }

        // Create the functions that went missing.
        // If the operation fails for a function now, then the
        // function remains in the active_instances, but it is
        // assigned no function instance.
        for (lid, spawn_req) in fun_to_be_created.into_iter() {
            let res = match self.select_node(&spawn_req) {
                Ok(node_id) => {
                    // Start the function instance.
                    match self.start_function_in_node(&spawn_req, &lid, &node_id).await {
                        Ok(_) => Ok(()),
                        Err(err) => Err(err),
                    }
                }
                Err(err) => Err(err),
            };
            if let Err(err) = res {
                log::error!("Error when creating a new function assigned with lid {}: {}", lid, err);
                match self.active_instances.get_mut(&lid).unwrap() {
                    crate::active_instance::ActiveInstance::Function(_spawn_req, instances) => {
                        instances.clear();
                        self.active_instances_changed = true;
                    }
                    crate::active_instance::ActiveInstance::Resource(_, _) => {
                        panic!("Expecting a function to be associated with LID {}, found a resource", lid)
                    }
                }
            }
        }

        // Create the resources that went missing.
        // If the operation fails for a resource now, then the
        // resource remains in the active_instances, but it is
        // assigned an invalid function instance.
        for (lid, start_req) in res_to_be_created.into_iter() {
            if let Err(err) = self.start_resource(start_req, lid).await {
                log::error!("Error when creating a new resource assigned with lid {}: {}", lid, err);
                match self.active_instances.get_mut(&lid).unwrap() {
                    crate::active_instance::ActiveInstance::Function(_, _) => {
                        panic!("expecting a resource to be associated with LID {}, found a function", lid)
                    }
                    crate::active_instance::ActiveInstance::Resource(_start_req, instance_id) => {
                        *instance_id = edgeless_api::function_instance::InstanceId::none();
                        self.active_instances_changed = true;
                    }
                }
            }
        }

        // Check if there are intents from the proxy.
        let deploy_intents = self.proxy.lock().await.retrieve_deploy_intents();
        let mut cordoned_uncordoned_nodes = false;
        for intent in deploy_intents {
            match intent {
                crate::deploy_intent::DeployIntent::Migrate(lid, targets) => {
                    match self.migrate(&lid, &targets).await {
                        Err(err) => log::warn!("Request to migrate '{}' declined: {}", lid, err),
                        Ok(target_node_id) => {
                            // Migration was successful.
                            log::info!("Request to migrate '{}' accepted, now running in '{}'", lid, target_node_id);

                            // Repatch the component migrated.
                            to_be_repatched.push(lid);

                            // Repatch all the component that depend on it.
                            for (origin_lid, output_mapping) in self.dependency_graph.iter() {
                                if output_mapping.values().contains(&lid) {
                                    to_be_repatched.push(*origin_lid);
                                }
                            }
                        }
                    }
                }
                crate::deploy_intent::DeployIntent::Cordon(node_id) => {
                    if let Some(desc) = self.nodes.get_mut(&node_id) {
                        desc.cordoned = true;
                        cordoned_uncordoned_nodes = true;
                    } else {
                        log::warn!("request to cordon unknown node '{}' ignored", node_id);
                    }
                }
                crate::deploy_intent::DeployIntent::Uncordon(node_id) => {
                    if let Some(desc) = self.nodes.get_mut(&node_id) {
                        desc.cordoned = false;
                        cordoned_uncordoned_nodes = true;
                    } else {
                        log::warn!("request to cordon unknown node '{}' ignored", node_id);
                    }
                }
            }
        }
        if cordoned_uncordoned_nodes {
            self.orchestration_logic.update_nodes(&self.nodes, &self.resource_providers);
        }

        // Repatch everything that needs to be repatched.
        self.apply_patches(to_be_repatched).await;

        // Update the proxy.
        let mut proxy = self.proxy.lock().await;
        if self.active_instances_changed {
            proxy.update_active_instances(&self.active_instances);
            self.active_instances_changed = false;
        }
        if self.dependency_graph_changed {
            proxy.update_dependency_graph(&self.dependency_graph);
            self.dependency_graph_changed = false;
        }
    }

    async fn reset(&mut self) {
        log::info!("Resetting the orchestration domain to a clean state");
        let mut function_lids = vec![];
        let mut resource_lids = vec![];
        for (lid, active_instance) in &self.active_instances {
            match active_instance {
                ActiveInstance::Function(_, _) => function_lids.push(*lid),
                ActiveInstance::Resource(_, _) => resource_lids.push(*lid),
            }
        }
        for lid in function_lids {
            self.stop_function_lid(lid).await;
        }
        for lid in resource_lids {
            self.stop_resource_lid(lid).await;
        }
    }
}
