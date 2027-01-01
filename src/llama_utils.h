#pragma once

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Stelle sicher, dass Json::Value im Build-Kontext deklariert ist (z. B. <json/json.h>).

namespace llama_utils {

inline std::string models_folder = "./models";

inline std::string extractBase64(std::string_view input) {
  constexpr std::string_view marker = "base64,";
  const auto pos = input.find(marker);
  if (pos == std::string_view::npos) {
    return {};
  }
  return std::string(input.substr(pos + marker.size()));
}

inline std::vector<unsigned char> FloatVectorToBytes(
    const std::vector<float>& floats) {
  const auto* bytes = reinterpret_cast<const unsigned char*>(floats.data());
  return std::vector<unsigned char>(bytes, bytes + floats.size() * sizeof(float));
}

inline std::string GetModelId(const Json::Value& json_body) {
  if (json_body.isMember("model") && !json_body["model"].isNull()) {
    return json_body["model"].asString();
  }
  if (json_body.isMember("model_alias") && !json_body["model_alias"].isNull()) {
    return json_body["model_alias"].asString();
  }

  const Json::Value& raw_path =
      (json_body.isMember("llama_model_path") && !json_body["llama_model_path"].isNull())
          ? json_body["llama_model_path"]
          : json_body["model_path"];
  if (!raw_path.isString()) {
    return {};
  }

  std::string path = raw_path.asString();
  std::replace(path.begin(), path.end(), '\\', '/');
  const auto slash = path.find_last_of('/');
  std::string_view name =
      (slash == std::string::npos) ? std::string_view(path)
                                   : std::string_view(path).substr(slash + 1);

  const auto dot = name.rfind(".gguf");
  if (dot != std::string_view::npos && dot + 5 == name.size()) {
    name = name.substr(0, dot);
  }
  return std::string(name);
}

}  // namespace llama_utils
