#pragma once

// Boost.Beast WebSocket server hosting ws://<host>:<port> (default 0.0.0.0:8765) — replaces the
// Python websockets bridge entirely. Accepts browser clients, keeps a session registry, and
// broadcast()s each per-hand JSON payload to every open session. Per cpp-coding-standards.md the
// registry mutex guards ONLY the session list (never held during inference). Each session
// serializes its writes through an asio strand with one async_write in flight at a time.

#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <boost/asio.hpp>
#include <boost/beast.hpp>

#include "config.h"

namespace omniedge {

class WebSocketSession : public std::enable_shared_from_this<WebSocketSession> {
public:
	explicit WebSocketSession(boost::asio::ip::tcp::socket&& socket);

	void run();   // perform the WebSocket handshake, then start the read loop
	void send(std::shared_ptr<const std::string> payload);  // thread-safe: posts to the strand
	void close();

private:
	void onAccept(boost::beast::error_code errorCode);
	void doRead();
	void onRead(boost::beast::error_code errorCode, std::size_t bytesTransferred);
	void onSend(std::shared_ptr<const std::string> payload);
	void doWrite();
	void onWrite(boost::beast::error_code errorCode, std::size_t bytesTransferred);

	boost::beast::websocket::stream<boost::beast::tcp_stream> ws_;
	boost::asio::strand<boost::asio::any_io_executor> strand_;
	boost::beast::flat_buffer buffer_;
	std::deque<std::shared_ptr<const std::string>> outbox_;
};

class WebSocketServer {
public:
	WebSocketServer(boost::asio::io_context& ioContext, const Config& config);

	void start();  // bind/listen on host:port and begin accepting (throws on bind failure)
	void broadcast(std::shared_ptr<const std::string> payload);
	void stop();   // close the acceptor and all live sessions (posted to the io_context)

private:
	void doAccept();
	void onAccept(boost::beast::error_code errorCode, boost::asio::ip::tcp::socket socket);

	boost::asio::io_context& ioContext_;
	boost::asio::ip::tcp::acceptor acceptor_;
	std::string host_;
	unsigned short port_;
	std::mutex sessionsMutex_;
	std::vector<std::weak_ptr<WebSocketSession>> sessions_;
};

}  // namespace omniedge
