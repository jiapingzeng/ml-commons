/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.bwc;

import java.io.IOException;
import java.net.URI;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.TimeUnit;

import org.opensearch.client.Request;
import org.opensearch.client.Response;
import org.opensearch.common.settings.Settings;
import org.opensearch.test.rest.OpenSearchRestTestCase;

/**
 * Base class for ml-commons upgrade tests. Each test runs once per upgrade round, against the same cluster, and
 * branches on {@link #getClusterType()}. Resources created in the old round must survive to the upgraded round, so
 * nothing is wiped between rounds.
 */
public abstract class MLCommonsUpgradeTestCase extends OpenSearchRestTestCase {

    protected static final String BWCSUITE_CLUSTER = "tests.rest.bwcsuite_cluster";
    protected static final String ROLLING_UPGRADE_FIRST_ROUND = "tests.rest.first_round";
    protected static final String BWC_VERSION = "tests.plugin_bwc_version";

    protected static final String ML_BASE_URI = "/_plugins/_ml";

    protected enum ClusterType {
        OLD,
        MIXED,
        UPGRADED;

        public static ClusterType instance(String value) {
            switch (value) {
                case "old_cluster":
                    return OLD;
                case "mixed_cluster":
                    return MIXED;
                case "upgraded_cluster":
                    return UPGRADED;
                default:
                    throw new IllegalArgumentException("unknown cluster type: " + value);
            }
        }
    }

    protected final ClusterType getClusterType() {
        return ClusterType.instance(System.getProperty(BWCSUITE_CLUSTER));
    }

    protected final boolean isFirstMixedRound() {
        return Boolean.parseBoolean(System.getProperty(ROLLING_UPGRADE_FIRST_ROUND, "false"));
    }

    protected final String getBWCVersion() {
        return System.getProperty(BWC_VERSION);
    }

    @Override
    protected final Settings restClientSettings() {
        // Waits for green health after a node restart can take longer than the default 60s socket timeout.
        return Settings.builder().put(super.restClientSettings()).put(OpenSearchRestTestCase.CLIENT_SOCKET_TIMEOUT, "120s").build();
    }

    @Override
    protected boolean preserveClusterUponCompletion() {
        return true;
    }

    @Override
    protected boolean preserveIndicesUponCompletion() {
        return true;
    }

    @Override
    protected boolean preserveTemplatesUponCompletion() {
        return true;
    }

    @Override
    protected boolean preserveReposUponCompletion() {
        return true;
    }

    protected Map<String, Object> performRequest(String method, String endpoint, String jsonBody) throws IOException {
        Request request = new Request(method, endpoint);
        if (jsonBody != null) {
            request.setJsonEntity(jsonBody);
        }
        Response response = client().performRequest(request);
        return entityAsMap(response);
    }

    /** Allows connectors to call the loopback mock endpoint. Persistent, so it survives node restarts. */
    protected void allowLoopbackConnectors() throws IOException {
        performRequest(
            "PUT",
            "/_cluster/settings",
            "{\"persistent\":{"
                + "\"plugins.ml_commons.trusted_connector_endpoints_regex\":[\"^http://127\\\\.0\\\\.0\\\\.1:[0-9]+/.*$\"],"
                + "\"plugins.ml_commons.connector.private_ip_enabled\":true}}"
        );
    }

    protected void resetLoopbackConnectorSettings() throws IOException {
        performRequest(
            "PUT",
            "/_cluster/settings",
            "{\"persistent\":{"
                + "\"plugins.ml_commons.trusted_connector_endpoints_regex\":null,"
                + "\"plugins.ml_commons.connector.private_ip_enabled\":null}}"
        );
    }

    protected String createEchoConnector(String name, int port) throws IOException {
        String body = String
            .format(
                Locale.ROOT,
                "{\"name\":\"%s\",\"description\":\"BWC loopback echo connector\",\"version\":1,\"protocol\":\"http\","
                    + "\"credential\":{\"api_key\":\"dummy\"},"
                    + "\"actions\":[{\"action_type\":\"predict\",\"method\":\"POST\","
                    + "\"url\":\"http://127.0.0.1:%d%s\","
                    + "\"headers\":{\"Authorization\":\"Bearer ${credential.api_key}\",\"Content-Type\":\"application/json\"},"
                    + "\"request_body\":\"{ \\\"input\\\": \\\"${parameters.input}\\\" }\"}]}",
                name,
                port,
                EchoEndpoint.PATH
            );
        return (String) performRequest("POST", ML_BASE_URI + "/connectors/_create", body).get("connector_id");
    }

    protected String registerRemoteModel(String name, String connectorId) throws IOException {
        String body = String
            .format(Locale.ROOT, "{\"name\":\"%s\",\"function_name\":\"remote\",\"connector_id\":\"%s\"}", name, connectorId);
        String modelId = (String) performRequest("POST", ML_BASE_URI + "/models/_register", body).get("model_id");
        assertNotNull("register model returned no model_id", modelId);
        return modelId;
    }

    protected void deployModel(String modelId) throws Exception {
        performRequest("POST", ML_BASE_URI + "/models/" + modelId + "/_deploy", null);
        assertBusy(() -> assertEquals("DEPLOYED", getModel(modelId).get("model_state")), 60, TimeUnit.SECONDS);
    }

    protected Map<String, Object> getModel(String modelId) throws IOException {
        return performRequest("GET", ML_BASE_URI + "/models/" + modelId, null);
    }

    @SuppressWarnings("unchecked")
    protected String findModelIdByName(String name) throws IOException {
        Map<String, Object> response = performRequest(
            "POST",
            ML_BASE_URI + "/models/_search",
            String.format(Locale.ROOT, "{\"query\":{\"match_phrase\":{\"name\":\"%s\"}},\"size\":10}", name)
        );
        List<Map<String, Object>> hits = (List<Map<String, Object>>) ((Map<String, Object>) response.get("hits")).get("hits");
        for (Map<String, Object> hit : hits) {
            Map<String, Object> source = (Map<String, Object>) hit.get("_source");
            if (name.equals(source.get("name"))) {
                return (String) hit.get("_id");
            }
        }
        throw new AssertionError("no model named " + name + " found after upgrade");
    }

    /** Reads the mock endpoint port from a connector created in an earlier round. */
    @SuppressWarnings("unchecked")
    protected int getEchoConnectorPort(String connectorId) throws IOException {
        Map<String, Object> connector = performRequest("GET", ML_BASE_URI + "/connectors/" + connectorId, null);
        Map<String, Object> action = ((List<Map<String, Object>>) connector.get("actions")).get(0);
        return URI.create((String) action.get("url")).getPort();
    }

    /** Predicts with retries, since a model may be redeploying right after a node restart. */
    @SuppressWarnings("unchecked")
    protected void assertEchoPredict(String modelId, String input) throws Exception {
        String body = String.format(Locale.ROOT, "{\"parameters\":{\"input\":\"%s\"}}", input);
        assertBusy(() -> {
            Map<String, Object> response = performRequest("POST", ML_BASE_URI + "/models/" + modelId + "/_predict", body);
            List<Map<String, Object>> results = (List<Map<String, Object>>) response.get("inference_results");
            Map<String, Object> output = ((List<Map<String, Object>>) results.get(0).get("output")).get(0);
            Map<String, Object> dataAsMap = (Map<String, Object>) output.get("dataAsMap");
            assertEquals(input, ((Map<String, Object>) dataAsMap.get("received")).get("input"));
        }, 60, TimeUnit.SECONDS);
    }

    protected void deleteRemoteModelAndConnector(String modelId, String connectorId) throws IOException {
        performRequest("POST", ML_BASE_URI + "/models/" + modelId + "/_undeploy", null);
        performRequest("DELETE", ML_BASE_URI + "/models/" + modelId, null);
        performRequest("DELETE", ML_BASE_URI + "/connectors/" + connectorId, null);
    }
}
