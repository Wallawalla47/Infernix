#include "serve/http_server.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

namespace {

using Json = nlohmann::json;
using infernix::serve::ServeOptions;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    ServeOptions options;
    options.max_request_bytes = 1234;

    const infernix::serve::ApiError media_budget = infernix::serve::request_error_to_api_error(
        infernix::RequestError(infernix::RequestErrorKind::MediaBudgetExceeded,
                             "vision tokens exceed processor budget"));
    failures += check(media_budget.status == 400 && media_budget.code == "media_budget_exceeded",
                      "media resource rejection did not map to HTTP 400");
    const infernix::serve::ApiError invalid_media = infernix::serve::request_error_to_api_error(
        infernix::RequestError(infernix::RequestErrorKind::InvalidMedia, "failed to open media"));
    failures += check(invalid_media.status == 400 && invalid_media.code == "invalid_media" &&
                          invalid_media.param == "messages",
                      "invalid media did not retain its client-input classification");
    const infernix::serve::ApiError context_limit = infernix::serve::request_error_to_api_error(
        infernix::RequestError(infernix::RequestErrorKind::ContextLengthExceeded,
                             "prepared prompt has 200 tokens, exceeding Engine max_context 128"));
    failures +=
        check(context_limit.status == 400 && context_limit.code == "context_length_exceeded" &&
                  context_limit.message.find("200 tokens") != std::string::npos &&
                  context_limit.message.find("128") != std::string::npos,
              "context rejection lost its HTTP classification or capacity details");
    const infernix::serve::ApiError counted = infernix::serve::request_error_to_api_error(
        infernix::RequestError(infernix::ContextLengthDetails{.prompt_tokens = 200, .max_context = 128}));
    failures += check(counted.status == 400 && counted.code == "context_length_exceeded" &&
                          counted.param == "messages" && counted.context_length &&
                          counted.message ==
                              "This model's maximum context length is 128 tokens. However, your messages "
                              "resulted in 200 tokens. Please reduce the length of the messages.",
                      "context overflow lost OpenAI's wording, which agent clients match to compact");
    const infernix::serve::ApiError bounded = infernix::serve::request_error_to_api_error(infernix::RequestError(
        infernix::ContextLengthDetails{.prompt_tokens = 512, .max_context = 128, .exact = false}));
    failures += check(bounded.message.find("resulted in more than 512 tokens.") != std::string::npos,
                      "a bounded recount claimed an exact prompt length");
    // The prompt's images together over the vision budget answer as a context overflow (agent clients
    // compact on it), with a note on what the counts are; a single item over capacity stays 400.
    const infernix::serve::ApiError vision = infernix::serve::request_error_to_api_error(infernix::RequestError(
        infernix::ContextLengthDetails{.prompt_tokens = 40'959, .max_context = 32'768, .exact = false, .vision = true}));
    failures += check(vision.status == 400 && vision.code == "context_length_exceeded" && vision.context_length &&
                          vision.context_length->vision &&
                          vision.message.starts_with("This model's maximum context length is 32768 tokens. However, "
                                                     "your messages resulted in more than 40959 tokens. Please reduce "
                                                     "the length of the messages. (") &&
                          vision.message.find("vision budget of 32768 tokens") != std::string::npos,
                      "an aggregate vision overflow did not answer in the context-overflow form");
    failures += check(counted.message.find("vision") == std::string::npos,
                      "a text context overflow carried the vision note");
    const infernix::serve::ApiError thinking_capacity = infernix::serve::request_error_to_api_error(
        infernix::RequestError(infernix::RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                             "thinking control suffix does not fit"));
    failures += check(thinking_capacity.status == 400 &&
                          thinking_capacity.code == "thinking_budget_capacity_insufficient" &&
                          thinking_capacity.param.empty(),
                      "thinking budget capacity error mapping mismatch");
    const infernix::serve::ApiError cancelled =
        infernix::serve::request_error_to_api_error(infernix::RequestError(
            infernix::RequestErrorKind::Cancelled, "request cancelled during preparation"));
    failures += check(cancelled.status == 499 && cancelled.code == "client_disconnected" &&
                          cancelled.param.empty(),
                      "preparation cancellation did not retain its HTTP classification");

    failures +=
        check(infernix::serve::matches_bearer_credential("Bearer secret", "secret") &&
                  infernix::serve::matches_bearer_credential("bearer secret", "secret") &&
                  infernix::serve::matches_bearer_credential("\tBEARER   secret\t", "secret"),
              "valid Bearer credentials were rejected because of scheme case or whitespace");
    failures += check(!infernix::serve::matches_bearer_credential("Basic secret", "secret") &&
                          !infernix::serve::matches_bearer_credential("Bearer wrong", "secret") &&
                          !infernix::serve::matches_bearer_credential("Bearersecret", "secret") &&
                          !infernix::serve::matches_bearer_credential("Bearer secret", ""),
                      "invalid Bearer credentials were accepted");

    httplib::Request messages_request;
    messages_request.path = "/v1/messages";
    httplib::Response messages_response;
    messages_response.status = 400;
    const auto initial_messages_result =
        infernix::serve::handle_unrendered_http_error(options, messages_request, messages_response);
    const std::string messages_request_id = messages_response.get_header_value("request-id");
    failures += check(initial_messages_result == httplib::Server::HandlerResponse::Unhandled &&
                          messages_response.body.empty() && messages_request_id.starts_with("req_"),
                      "Anthropic HTTP request ID was not established before error rendering");
    messages_response.status = 413;
    const auto messages_result =
        infernix::serve::handle_unrendered_http_error(options, messages_request, messages_response);
    const Json messages_body = Json::parse(messages_response.body);
    failures += check(messages_result == httplib::Server::HandlerResponse::Handled &&
                          messages_body.at("type") == "error" &&
                          messages_body.at("error").at("type") == "request_too_large" &&
                          messages_body.at("request_id").get<std::string>().starts_with("req_") &&
                          messages_body.at("request_id") == messages_request_id &&
                          messages_response.get_header_value_count("request-id") == 1 &&
                          messages_response.get_header_value("request-id") ==
                              messages_body.at("request_id").get<std::string>() &&
                          !messages_response.has_header("x-request-id") &&
                          messages_body.at("error").at("message").get<std::string>().find(
                              "1234 bytes") != std::string::npos,
                      "empty Anthropic 413 did not become a payload-limit error");

    httplib::Request openai_request;
    openai_request.path = "/v1/responses";
    httplib::Response openai_response;
    openai_response.status = 413;
    const auto openai_result =
        infernix::serve::handle_unrendered_http_error(options, openai_request, openai_response);
    const Json openai_body = Json::parse(openai_response.body);
    failures += check(openai_result == httplib::Server::HandlerResponse::Handled &&
                          openai_body.at("error").at("code") == "request_too_large" &&
                          openai_response.get_header_value_count("x-request-id") == 1 &&
                          openai_response.get_header_value("x-request-id").starts_with("req_") &&
                          openai_body.at("error").at("message").get<std::string>().find(
                              "1234 bytes") != std::string::npos,
                      "empty OpenAI 413 did not become a payload-limit error");

    // cpp-httplib refuses a web form's body over 8 KiB with the same empty 413. The body is within the server's limit, so
    // the answer names the content type to send. A form over the server's limit is the payload limit's, also when part of
    // it was read, and so is a JSON body.
    ServeOptions roomy;
    roomy.max_request_bytes = 100000;
    const auto refuse       = [&](const char* path, const char* type, std::size_t read, std::size_t length) {
        httplib::Request request;
        request.path = path;
        request.body.assign(read, 'x');
        request.set_header("Content-Type", type);
        request.set_header("Content-Length", std::to_string(length));
        httplib::Response response;
        response.status = 413;
        (void)infernix::serve::handle_unrendered_http_error(roomy, request, response);
        return response;
    };
    for (const char* type : {"application/x-www-form-urlencoded", "Application/X-WWW-Form-Urlencoded ; charset=UTF-8"}) {
        const httplib::Response form = refuse("/v1/chat/completions", type, 9000, 9000);
        const Json error             = Json::parse(form.body).at("error");
        failures += check(form.status == 415 && error.at("code") == "unsupported_content_type" &&
                              error.at("message").get<std::string>().find("Content-Type: application/json") != std::string::npos &&
                              error.at("message").get<std::string>().find("100000") == std::string::npos,
                          "a JSON body sent as a web form was refused for a limit it did not exceed");
        const httplib::Response message = refuse("/v1/messages", type, 9000, 9000);
        failures += check(message.status == 415 && Json::parse(message.body).at("error").at("type") == "invalid_request_error" &&
                              message.has_header("request-id"),
                          "a form refused on the Anthropic route lost its envelope");
        failures += check(refuse("/v1/responses", type, 99000, 200000).status == 413,
                          "a form over the server's own limit was not refused for that limit");
    }
    failures += check(refuse("/v1/responses", "application/json", 99000, 200000).status == 413,
                      "a JSON body over the server's limit was not refused for that limit");

    httplib::Request missing_messages_request;
    missing_messages_request.path = "/v1/messages/missing";
    httplib::Response missing_messages_response;
    missing_messages_response.status = 404;
    missing_messages_response.set_header("request-id", "req_existing");
    const auto missing_messages_result = infernix::serve::handle_unrendered_http_error(
        options, missing_messages_request, missing_messages_response);
    const Json missing_messages_body = Json::parse(missing_messages_response.body);
    failures +=
        check(missing_messages_result == httplib::Server::HandlerResponse::Handled &&
                  missing_messages_response.status == 404 &&
                  missing_messages_body.at("error").at("type") == "not_found_error" &&
                  missing_messages_body.at("request_id").get<std::string>().starts_with("req_") &&
                  missing_messages_body.at("request_id") == "req_existing" &&
                  missing_messages_response.get_header_value_count("request-id") == 1 &&
                  missing_messages_response.get_header_value("request-id") ==
                      missing_messages_body.at("request_id").get<std::string>(),
              "missing Anthropic resource did not use the protocol error envelope");

    httplib::Response authored_messages_response;
    authored_messages_response.status = 413;
    authored_messages_response.set_header("request-id", "req_authored");
    authored_messages_response.set_content(
        R"({"type":"error","error":{"type":"request_too_large"},"request_id":"req_authored"})",
        "application/json");
    const std::string authored_messages_body = authored_messages_response.body;
    const auto authored_messages_result      = infernix::serve::handle_unrendered_http_error(
        options, messages_request, authored_messages_response);
    failures +=
        check(authored_messages_result == httplib::Server::HandlerResponse::Unhandled &&
                  authored_messages_response.body == authored_messages_body &&
                  authored_messages_response.get_header_value_count("request-id") == 1 &&
                  authored_messages_response.get_header_value("request-id") == "req_authored",
              "application-authored Anthropic error or its request ID was overwritten");

    httplib::Response authored_response;
    authored_response.status = 413;
    authored_response.set_header("x-request-id", "req_existing");
    authored_response.set_content(R"({"error":{"code":"application_error"}})", "application/json");
    const std::string authored_body = authored_response.body;
    const auto authored_result =
        infernix::serve::handle_unrendered_http_error(options, openai_request, authored_response);
    failures += check(authored_result == httplib::Server::HandlerResponse::Unhandled &&
                          authored_response.body == authored_body &&
                          authored_response.get_header_value_count("x-request-id") == 1 &&
                          authored_response.get_header_value("x-request-id") == "req_existing",
                      "application-authored 413 or its request ID was overwritten");

    httplib::Response other_response;
    other_response.status = 400;
    const auto other_result =
        infernix::serve::handle_unrendered_http_error(options, openai_request, other_response);
    failures += check(other_result == httplib::Server::HandlerResponse::Unhandled &&
                          other_response.body.empty(),
                      "non-413 response was changed by the payload-limit handler");

    // IC-D543: cpp-httplib refuses HTTP/1.1 without a Host line before it reads the body: not a body cut short.
    httplib::Request hostless;
    hostless.path    = "/v1/chat/completions";
    hostless.version = "HTTP/1.1";
    hostless.set_header("Content-Length", "100");
    httplib::Response hostless_response;
    hostless_response.status = 400;
    const auto hostless_result =
        infernix::serve::handle_unrendered_http_error(options, hostless, hostless_response);
    failures += check(hostless_result == httplib::Server::HandlerResponse::Unhandled && hostless_response.body.empty(),
                      "a request without a Host line was called an incomplete body");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
