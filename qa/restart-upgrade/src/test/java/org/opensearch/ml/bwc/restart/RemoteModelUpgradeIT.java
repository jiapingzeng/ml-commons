/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.bwc.restart;

import org.opensearch.ml.bwc.EchoEndpoint;
import org.opensearch.ml.bwc.MLCommonsUpgradeTestCase;

/**
 * Smoke test for the restart-upgrade path: a connector and remote model created on the old cluster still predict
 * after every node is upgraded at once.
 */
public class RemoteModelUpgradeIT extends MLCommonsUpgradeTestCase {

    private static final String CONNECTOR_NAME = "bwc-restart-echo-connector";
    private static final String MODEL_NAME = "bwc-restart-echo-model";

    public void testRemoteModel_E2EFlow() throws Exception {
        switch (getClusterType()) {
            case OLD:
                allowLoopbackConnectors();
                try (EchoEndpoint endpoint = EchoEndpoint.start(getEchoPort())) {
                    String connectorId = createEchoConnector(CONNECTOR_NAME, getEchoPort());
                    String modelId = registerRemoteModel(MODEL_NAME, connectorId);
                    deployModel(modelId);
                    assertEchoPredict(modelId, "old");
                }
                break;
            case UPGRADED:
                String modelId = findModelIdByName(MODEL_NAME);
                String connectorId = (String) getModel(modelId).get("connector_id");
                try (EchoEndpoint endpoint = EchoEndpoint.start(getEchoPort())) {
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
