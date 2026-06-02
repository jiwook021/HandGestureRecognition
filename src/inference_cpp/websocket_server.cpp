// Implementation of WebSocketServer / WebSocketSession — Boost.Beast async WebSocket bridge hosting
// ws://<host>:<port>. Replaces the Python websockets bridge entirely. Each session serializes its
// writes through an asio strand with one async_write in flight at a time; the registry mutex guards
// ONLY the session list (never held during inference), per cpp-coding-standards.md.

#include "websocket_server.h"

#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <boost/asio.hpp>
#include <boost/beast.hpp>

#include <spdlog/spdlog.h>

#include "config.h"

namespace omniedge {

namespace beast = boost::beast;
namespace websocket = boost::beast::websocket;
namespace asio = boost::asio;
using tcp = boost::asio::ip::tcp;

// ------------------------------------------------------------------------------------------- //
// WebSocketSession                                                                            //
// ------------------------------------------------------------------------------------------- //
WebSocketSession::WebSocketSession(tcp::socket&& socket)
	: ws_(std::move(socket)), strand_(asio::make_strand(ws_.get_executor())) {}

void WebSocketSession::run() {
	// Accept the WebSocket handshake on the strand, then start the read loop.
	asio::dispatch(strand_, beast::bind_front_handler(
		[self = shared_from_this()]() {
			self->ws_.async_accept(beast::bind_front_handler(
				&WebSocketSession::onAccept, self));
		}));
}

void WebSocketSession::onAccept(beast::error_code errorCode) {
	if (errorCode) {
		spdlog::warn("websocket accept failed: {}", errorCode.message());
		return;
	}
	doRead();
}

void WebSocketSession::doRead() {
	// Read purely to detect client close; payloads are discarded.
	ws_.async_read(buffer_, beast::bind_front_handler(
		&WebSocketSession::onRead, shared_from_this()));
}

void WebSocketSession::onRead(beast::error_code errorCode, std::size_t bytesTransferred) {
	(void)bytesTransferred;
	if (errorCode) {
		// websocket::error::closed or any transport error ends the read loop / session.
		return;
	}
	buffer_.consume(buffer_.size());  // discard inbound payload
	doRead();
}

void WebSocketSession::send(std::shared_ptr<const std::string> payload) {
	// Thread-safe entry point: hop onto the strand before touching outbox_.
	asio::post(strand_, beast::bind_front_handler(
		&WebSocketSession::onSend, shared_from_this(), std::move(payload)));
}

void WebSocketSession::onSend(std::shared_ptr<const std::string> payload) {
	const bool writeInFlight = !outbox_.empty();
	outbox_.push_back(std::move(payload));
	if (!writeInFlight) {
		doWrite();  // kick off the single in-flight write only when the queue was empty
	}
}

void WebSocketSession::doWrite() {
	ws_.text(true);
	ws_.async_write(asio::buffer(*outbox_.front()), beast::bind_front_handler(
		&WebSocketSession::onWrite, shared_from_this()));
}

void WebSocketSession::onWrite(beast::error_code errorCode, std::size_t bytesTransferred) {
	(void)bytesTransferred;
	if (errorCode) {
		spdlog::warn("websocket write failed: {}", errorCode.message());
		return;
	}
	outbox_.pop_front();
	if (!outbox_.empty()) {
		doWrite();  // chain the next queued payload
	}
}

void WebSocketSession::close() {
	asio::post(strand_, beast::bind_front_handler(
		[self = shared_from_this()]() {
			beast::error_code errorCode;
			self->ws_.close(websocket::close_code::normal, errorCode);
		}));
}

// ------------------------------------------------------------------------------------------- //
// WebSocketServer                                                                             //
// ------------------------------------------------------------------------------------------- //
WebSocketServer::WebSocketServer(asio::io_context& ioContext, const Config& config)
	: ioContext_(ioContext),
	  acceptor_(asio::make_strand(ioContext)),
	  host_(config.wsHost),
	  port_(static_cast<unsigned short>(config.wsPort)) {}

void WebSocketServer::start() {
	beast::error_code errorCode;
	const tcp::endpoint endpoint(asio::ip::make_address(host_), port_);

	acceptor_.open(endpoint.protocol(), errorCode);
	if (errorCode) {
		throw std::runtime_error("websocket acceptor open failed: " + errorCode.message());
	}
	acceptor_.set_option(asio::socket_base::reuse_address(true), errorCode);
	if (errorCode) {
		throw std::runtime_error("websocket acceptor set reuse_address failed: " +
			errorCode.message());
	}
	acceptor_.bind(endpoint, errorCode);
	if (errorCode) {
		throw std::runtime_error("websocket acceptor bind failed on " + host_ + ":" +
			std::to_string(port_) + ": " + errorCode.message());
	}
	acceptor_.listen(asio::socket_base::max_listen_connections, errorCode);
	if (errorCode) {
		throw std::runtime_error("websocket acceptor listen failed: " + errorCode.message());
	}

	spdlog::info("websocket server listening on ws://{}:{}", host_, port_);
	doAccept();
}

void WebSocketServer::doAccept() {
	acceptor_.async_accept(asio::make_strand(ioContext_), beast::bind_front_handler(
		&WebSocketServer::onAccept, this));
}

void WebSocketServer::onAccept(beast::error_code errorCode, tcp::socket socket) {
	if (errorCode) {
		if (errorCode == asio::error::operation_aborted) {
			return;  // acceptor closed by stop(); stop accepting
		}
		spdlog::warn("websocket accept failed: {}", errorCode.message());
	} else {
		auto session = std::make_shared<WebSocketSession>(std::move(socket));
		session->run();
		{
			const std::lock_guard<std::mutex> lock(sessionsMutex_);  // registry-only lock
			sessions_.emplace_back(session);
		}
	}
	doAccept();  // keep accepting
}

void WebSocketServer::broadcast(std::shared_ptr<const std::string> payload) {
	const std::lock_guard<std::mutex> lock(sessionsMutex_);
	std::size_t writeIndex = 0;
	for (std::size_t readIndex = 0; readIndex < sessions_.size(); ++readIndex) {
		if (auto session = sessions_[readIndex].lock()) {
			session->send(payload);
			sessions_[writeIndex] = std::move(sessions_[readIndex]);
			++writeIndex;
		}
		// expired weak_ptrs are pruned by not copying them forward
	}
	sessions_.resize(writeIndex);
}

void WebSocketServer::stop() {
	asio::post(ioContext_, [this]() {
		beast::error_code errorCode;
		acceptor_.close(errorCode);
		const std::lock_guard<std::mutex> lock(sessionsMutex_);
		for (auto& weakSession : sessions_) {
			if (auto session = weakSession.lock()) {
				session->close();
			}
		}
		sessions_.clear();
	});
}

}  // namespace omniedge
