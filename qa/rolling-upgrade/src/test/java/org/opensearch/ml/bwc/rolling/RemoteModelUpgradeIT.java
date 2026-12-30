/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.bwc.rolling;

import org.opensearch.ml.bwc.EchoEndpoint;
import org.opensearch.ml.bwc.MLCommonsUpgradeTestCase;

/**
 * Smoke test for the rolling-upgrade path: a connector and remote model created on the old cluster predict on each
 * mixed-version round and on the fully upgraded cluster.
 */
public class RemoteModelUpgradeIT extends MLCommonsUpgradeTestCase {

    private static final String CONNECTOR_NAME = "bwc-rolling-echo-connector";
    private static final String MODEL_NAME = "bwc-rolling-echo-model";

    public void testRemoteModel_E2EFlow() throws Exception {
        if (getClusterType() == ClusterType.OLD) {
            allowLoopbackConnectors();
            try (EchoEndpoint endpoint = EchoEndpoint.start(0)) {
                String connectorId = createEchoConnector(CONNECTOR_NAME, endpoint.port());
                String modelId = registerRemoteModel(MODEL_NAME, connectorId);
                deployModel(modelId);
                assertEchoPredict(modelId, "old");
            }
            return;
        }

        String modelId = findModelIdByName(MODEL_NAME);
        String connectorId = (String) getModel(modelId).get("connector_id");
        try (EchoEndpoint endpoint = EchoEndpoint.start(getEchoConnectorPort(connectorId))) {
            switch (getClusterType()) {
                case MIXED:
                    assertEchoPredict(modelId, isFirstMixedRound() ? "mixed-first" : "mixed-second");
                    break;
                case UPGRADED:
                    try {
                        assertEchoPredict(modelId, "upgraded");
                    } finally {
                        deleteRemoteModelAndConnector(modelId, connectorId);
                        resetLoopbackConnectorSettings();
                    }
                    break;
                default:
                    throw new IllegalStateException("Unexpected value: " + getClusterType());
            }
        }
    }
}
