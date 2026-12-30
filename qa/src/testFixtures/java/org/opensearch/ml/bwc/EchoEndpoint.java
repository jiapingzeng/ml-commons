/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.bwc;

import java.io.Closeable;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;

import org.opensearch.common.SuppressForbidden;

import com.sun.net.httpserver.HttpServer;

/**
 * Loopback HTTP endpoint that returns the request body as {@code {"received": <body>}}, so remote models can predict
 * without provider keys. Start it on port 0 in the old round; later rounds run in a new JVM and rebind the port stored
 * in the connector.
 */
@SuppressForbidden(reason = "loopback mock endpoint for connector tests")
public final class EchoEndpoint implements Closeable {

    public static final String PATH = "/invoke";

    private final HttpServer server;

    private EchoEndpoint(HttpServer server) {
        this.server = server;
    }

    public static EchoEndpoint start(int port) throws IOException {
        HttpServer server = HttpServer.create(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), port), 0);
        server.createContext(PATH, exchange -> {
            byte[] requestBody;
            try (InputStream in = exchange.getRequestBody()) {
                requestBody = in.readAllBytes();
            }
            byte[] response = ("{\"received\":" + new String(requestBody, StandardCharsets.UTF_8) + "}").getBytes(StandardCharsets.UTF_8);
            exchange.getResponseHeaders().add("Content-Type", "application/json");
            exchange.sendResponseHeaders(200, response.length);
            try (OutputStream out = exchange.getResponseBody()) {
                out.write(response);
            }
        });
        server.start();
        return new EchoEndpoint(server);
    }

    public int port() {
        return server.getAddress().getPort();
    }

    @Override
    public void close() {
        server.stop(0);
    }
}
