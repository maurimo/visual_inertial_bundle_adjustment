/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <point_observation/RawObservationLog.h>

#include <stdio.h> // popen, getline (POSIX)
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace visual_inertial_ba {
namespace {

// Lines of a text file; a .zst file is decompressed by a child process
class LineReader {
 public:
  explicit LineReader(const std::filesystem::path& path) : name_(path.string()) {
    if (!std::filesystem::exists(path)) {
      throw std::runtime_error("Cannot open file: " + name_);
    }
    piped_ = path.extension() == ".zst";
    if (piped_) {
      std::string quoted = "'";
      for (const char c : name_) {
        quoted += c == '\'' ? std::string("'\\''") : std::string(1, c);
      }
      quoted += "'";
      file_ = popen(("zstd -dc -- " + quoted).c_str(), "r");
    } else {
      file_ = fopen(name_.c_str(), "r");
    }
    if (file_ == nullptr) {
      throw std::runtime_error("Cannot open file: " + name_);
    }
  }

  LineReader(const LineReader&) = delete;
  LineReader& operator=(const LineReader&) = delete;

  ~LineReader() {
    if (file_ != nullptr) {
      piped_ ? pclose(file_) : fclose(file_);
    }
    free(line_);
  }

  // nullptr at the end of the file (a read error or a failed decompression throws)
  const char* next() {
    if (getline(&line_, &capacity_, file_) < 0) {
      const bool bad = ferror(file_) != 0;
      const int rc = piped_ ? pclose(file_) : fclose(file_);
      file_ = nullptr;
      if (bad || rc != 0) {
        throw std::runtime_error(name_ + ": read error" + (piped_ ? " (zstd -dc failed)" : ""));
      }
      return nullptr;
    }
    lineNumber_++;
    return line_;
  }

  [[noreturn]] void error(const std::string& what) const {
    throw std::runtime_error(name_ + ":" + std::to_string(lineNumber_) + ": " + what);
  }

 private:
  std::string name_;
  bool piped_ = false;
  FILE* file_ = nullptr;
  char* line_ = nullptr;
  size_t capacity_ = 0;
  int64_t lineNumber_ = 0;
};

// Blank-separated numeric fields of a line
class Fields {
 public:
  Fields(const LineReader& reader, const char* line) : reader_(reader), p_(line) {}

  bool atEnd() {
    while (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n') {
      p_++;
    }
    return *p_ == '\0';
  }

  int64_t integer() {
    char* end = nullptr;
    const int64_t v = atEnd() ? 0 : std::strtoll(p_, &end, 10);
    advance(end);
    return v;
  }

  double real() {
    char* end = nullptr;
    const double v = atEnd() ? 0.0 : std::strtod(p_, &end);
    advance(end);
    return v;
  }

 private:
  void advance(const char* end) {
    if (end == nullptr || end == p_ || (*end != ' ' && *end != '\t' && *end != '\r' && *end != '\n' && *end != '\0')) {
      reader_.error("missing or malformed field");
    }
    p_ = end;
  }

  const LineReader& reader_;
  const char* p_;
};

bool isDataLine(const char* line) {
  while (*line == ' ' || *line == '\t') {
    line++;
  }
  return *line != '#' && *line != '\n' && *line != '\r' && *line != '\0';
}

struct Frame {
  int64_t timestampUs = -1; // -1: the frame is not used
  uint32_t skipCameras = 0; // bit k: the observations of camera k are left out
};

std::vector<Frame> readFrameTable(const RawObservationLogSettings& s, const std::unordered_set<int64_t>& rigs) {
  std::vector<Frame> frames;
  LineReader in(s.frameTable);
  size_t used = 0;
  while (const char* line = in.next()) {
    if (!isDataLine(line)) {
      continue;
    }
    Fields f(in, line);
    const int64_t frame = f.integer(), tNs = f.integer(), lineCausal = f.integer();
    f.integer(); // line_smoothed: for other readers
    Frame out;
    out.skipCameras = f.atEnd() ? 0 : static_cast<uint32_t>(f.integer());
    const bool keep = !f.atEnd() && f.integer() != 0;
    if (frame != static_cast<int64_t>(frames.size())) {
      in.error("frames must be numbered 0, 1, 2, ...");
    }
    if (lineCausal >= 0 && (lineCausal % s.every == 0 || keep) && rigs.count(tNs / 1000) > 0) {
      out.timestampUs = tNs / 1000;
      used++;
    }
    frames.push_back(out);
  }
  std::cout << "Raw observation log: frame table of " << frames.size() << " frames, " << used
            << " of them key rigs (every " << s.every << ", and the frames marked 'keep')" << std::endl;
  return frames;
}

std::unordered_set<int64_t> readSkipIds(const std::filesystem::path& path) {
  std::unordered_set<int64_t> ids;
  if (path.empty()) {
    return ids;
  }
  LineReader in(path);
  while (const char* line = in.next()) {
    if (!isDataLine(line)) {
      continue;
    }
    // number of fields
    int n = 0;
    for (const char* p = line; *p != '\0'; p++) {
      const auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\0'; };
      n += !blank(p[0]) && blank(p[1]);
    }
    if (n != 1 && n != 6) {
      continue; // (markers of the tie log)
    }
    Fields f(in, line);
    const int64_t first = f.integer();
    ids.insert(n == 1 ? first : f.integer());
  }
  return ids;
}

struct Vec2d {
  double x, y;
};

// Pixel -> ideal image plane: g(theta) times the direction of the ray in the image, with
// g(theta) = theta (1 + 0.01 theta^2 - 0.002 theta^4).
// The operations and their order are part of the result (docs/raw_observation_log.md, "Exactness"): the central
// differences below amplify the last bits, and the weights must be those of the inputs written as csv. An
// iteration that returns its own argument would repeat it forever, so stopping there changes nothing.
Vec2d idealPoint(const std::array<double, 15>& P, double px, double py) {
  const double f = P[0], cx = P[1], cy = P[2];
  const double* const ak = &P[3];
  const double* const ap = &P[9];
  const double* const a = &P[11];
  constexpr int kIterations = 30;
  const double ux = (px - cx) / f, uy = (py - cy) / f;
  double xx = ux, xy = uy;
  for (int it = 0; it < kIterations; it++) {
    const double r2 = xx * xx + xy * xy, r4 = r2 * r2, tp = 2 * (xx * ap[0] + xy * ap[1]);
    const double ex = xx + tp * xx + r2 * ap[0] + a[0] * r2 + a[1] * r4 - ux;
    const double ey = xy + tp * xy + r2 * ap[1] + a[2] * r2 + a[3] * r4 - uy;
    const double dx = 2 * xx, dy = 2 * xy;
    const double j00 = 1 + tp + 2 * ap[0] * xx + dx * (ap[0] + a[0] + 2 * a[1] * r2);
    const double j01 = 2 * ap[1] * xx + dy * (ap[0] + a[0] + 2 * a[1] * r2);
    const double j10 = 2 * ap[0] * xy + dx * (ap[1] + a[2] + 2 * a[3] * r2);
    const double j11 = 1 + tp + 2 * ap[1] * xy + dy * (ap[1] + a[2] + 2 * a[3] * r2);
    const double det = j00 * j11 - j01 * j10;
    const double nx = xx - (j11 * ex - j01 * ey) / det, ny = xy - (-j10 * ex + j00 * ey) / det;
    const bool fixed = nx == xx && ny == xy;
    xx = nx;
    xy = ny;
    if (fixed) {
      break;
    }
  }
  const double rd = std::hypot(xx, xy);
  double th = rd;
  for (int it = 0; it < kIterations; it++) {
    const double t2 = th * th;
    double aa = 1.0, da = 1.0, pp = t2;
    for (int i = 0; i < 6; i++) {
      aa += ak[i] * pp;
      da += (2 * i + 3) * ak[i] * pp;
      pp = pp * t2;
    }
    const double nth = th - (th * aa - rd) / da;
    const bool fixed = nth == th;
    th = nth;
    if (fixed) {
      break;
    }
  }
  const double dirX = xx / rd, dirY = xy / rd;
  const double t2 = th * th;
  const double g = th * (1 + 0.01 * t2 - 0.002 * t2 * t2);
  return {g * dirX, g * dirY};
}

// 8 significant digits, as the observations of an input folder are written
double rounded(double v) {
  char text[40];
  snprintf(text, sizeof(text), "%.8g", v);
  return std::strtod(text, nullptr);
}

// sqrt information of an observation at a pixel: d(ideal point) / d(pixel), scaled by weight * focal / sigma
Eigen::Matrix2f sqrtInformation(const RawObservationCamera& cam, double px, double py, double scale) {
  constexpr double h = 1e-3;
  const Vec2d a = idealPoint(cam.params, px + h, py), b = idealPoint(cam.params, px - h, py);
  const Vec2d c = idealPoint(cam.params, px, py + h), d = idealPoint(cam.params, px, py - h);
  Eigen::Matrix2f m;
  m(0, 0) = static_cast<float>(rounded((a.x - b.x) / (2 * h) * scale));
  m(0, 1) = static_cast<float>(rounded((c.x - d.x) / (2 * h) * scale));
  m(1, 0) = static_cast<float>(rounded((a.y - b.y) / (2 * h) * scale));
  m(1, 1) = static_cast<float>(rounded((c.y - d.y) / (2 * h) * scale));
  return m;
}

// Appends the tie tracks: one landmark each; rowSigma gets the sigma of every appended observation
void readTies(
    const RawObservationLogSettings& s,
    size_t numCameras,
    const std::vector<Frame>& frames,
    RawObservations& r,
    std::vector<double>& pixels,
    std::vector<double>& rowSigma) {
  struct Row {
    PointObservation o;
    double px, py, sigma;
    bool host;
  };
  std::vector<Row> rows;
  std::unordered_set<int64_t> tracksRead;
  std::set<std::tuple<int64_t, int64_t, int>> seen; // track, time, camera
  int64_t numRows = 0, notUsed = 0, offRig = 0, offRigHosts = 0, skippedCamera = 0, duplicates = 0;
  {
    LineReader in(s.ties);
    while (const char* line = in.next()) {
      if (!isDataLine(line)) {
        continue;
      }
      Fields f(in, line);
      Row row;
      const int64_t track = f.integer(), frame = f.integer();
      row.o.cameraIndex = static_cast<int>(f.integer());
      row.px = f.real();
      row.py = f.real();
      row.sigma = f.real();
      const int64_t role = f.integer(), code = f.integer();
      if (track < 0 || frame < 0 || frame >= static_cast<int64_t>(frames.size()) || row.o.cameraIndex < 0 ||
          row.o.cameraIndex > 31 || !(row.sigma > 0.0) || role < 0 || role > 1) {
        in.error("unexpected track, frame, camera, sigma or role");
      }
      numRows++;
      tracksRead.insert(track);
      row.host = role == 1;
      if (s.tieUsedOnly && !row.host && code != 1 && code != 4) {
        notUsed++;
        continue;
      }
      const Frame& fr = frames[frame];
      if (fr.timestampUs < 0) {
        offRig++;
        offRigHosts += row.host;
        continue;
      }
      if (row.o.cameraIndex >= static_cast<int>(numCameras) || ((fr.skipCameras >> row.o.cameraIndex) & 1u) != 0) {
        skippedCamera++;
        continue;
      }
      // (a later observation can be the host pixel of another of the filter's points: one measurement)
      if (!seen.emplace(track, fr.timestampUs, row.o.cameraIndex).second) {
        duplicates++;
        continue;
      }
      row.o.pointId = kTiePointIdBase + track;
      row.o.captureTimestampUs = fr.timestampUs;
      row.o.projectionBaseRes = Eigen::Vector2f(static_cast<float>(row.px), static_cast<float>(row.py));
      row.o.sqrtH_BaseRes.setZero();
      rows.push_back(row);
    }
  }
  // a track needs two key rigs, and is a tie only with its pixel in the old frame
  std::unordered_map<int64_t, std::set<int64_t>> rigsOf;
  std::unordered_set<int64_t> hosted;
  for (const auto& row : rows) {
    rigsOf[row.o.pointId].insert(row.o.captureTimestampUs);
    if (row.host) {
      hosted.insert(row.o.pointId);
    }
  }
  int64_t shortRows = 0, hosts = 0, noHost = 0;
  double maxSpanSec = 0.0;
  for (const auto& row : rows) {
    const auto& rigs = rigsOf[row.o.pointId];
    if (rigs.size() < 2) {
      shortRows++;
      continue;
    }
    if (r.tiePointIds.insert(row.o.pointId).second) {
      noHost += hosted.count(row.o.pointId) == 0;
      maxSpanSec = std::max(maxSpanSec, 1e-6 * static_cast<double>(*rigs.rbegin() - *rigs.begin()));
    }
    hosts += row.host;
    r.observations.push_back(row.o);
    r.kinds.push_back(0); // corner
    pixels.push_back(row.px);
    pixels.push_back(row.py);
    rowSigma.push_back(s.tieSigmaFactor * row.sigma);
  }
  std::cout << "Tie tracks: " << s.ties.string() << ": " << tracksRead.size() << " tracks, " << numRows
            << " rows; left out, in this order: " << notUsed << " not used, " << offRig
            << " at frames that are no key rig (" << offRigHosts << " of them pixels in old frames), " << skippedCamera
            << " of a camera without image or model, " << duplicates << " repeated, " << shortRows
            << " of tracks left in one key rig; " << r.tiePointIds.size() << " tracks (" << noHost
            << " without a pixel in an old frame) with " << rowSigma.size() << " observations (" << hosts
            << " in old frames), longest " << maxSpanSec << " s, sigma x " << s.tieSigmaFactor << std::endl;
}

// Keeps the observations of which keep[i] is set
void compact(RawObservations& r, std::vector<double>& pixels, const std::vector<char>& keep) {
  size_t n = 0;
  for (size_t i = 0; i < keep.size(); i++) {
    if (keep[i]) {
      r.observations[n] = r.observations[i];
      r.kinds[n] = r.kinds[i];
      pixels[2 * n] = pixels[2 * i];
      pixels[2 * n + 1] = pixels[2 * i + 1];
      n++;
    }
  }
  r.observations.resize(n);
  r.kinds.resize(n);
  pixels.resize(2 * n);
}

} // namespace

RawObservations readRawObservationLog(
    const RawObservationLogSettings& s,
    const std::vector<RawObservationCamera>& cameras,
    const std::unordered_set<int64_t>& rigTimestampsUs) {
  if (s.frameTable.empty()) {
    throw std::runtime_error("the raw observation log needs its frame table");
  }
  if (!(s.idealFocal > 0.0) || !(s.sigmaPx > 0.0) || s.every < 1) {
    throw std::runtime_error("raw observation log: the focal, the sigma and the frame step must be positive");
  }
  const std::vector<Frame> frames = readFrameTable(s, rigTimestampsUs);
  const std::unordered_set<int64_t> skipIds = readSkipIds(s.skipIds);

  RawObservations r;
  std::vector<double> pixels; // px, py in double: the weights are computed from these
  std::array<int64_t, 5> byCode{};
  int64_t rows = 0, notUsed = 0, skippedId = 0, offRig = 0, skippedCamera = 0;
  {
    LineReader in(s.log);
    while (const char* line = in.next()) {
      if (!isDataLine(line)) {
        continue;
      }
      Fields f(in, line);
      const int64_t frame = f.integer();
      PointObservation o;
      o.pointId = f.integer();
      o.cameraIndex = static_cast<int>(f.integer());
      const double px = f.real(), py = f.real();
      const int64_t kind = f.integer(), code = f.integer();
      if (frame < 0 || frame >= static_cast<int64_t>(frames.size())) {
        in.error("frame not in the frame table");
      }
      if (code < 0 || code > 4 || kind < 0 || kind > 2 || o.cameraIndex < 0 || o.cameraIndex > 31) {
        in.error("unexpected camera, kind or use code");
      }
      rows++;
      byCode[code]++;
      if (s.usedOnly && code != 1 && code != 4) {
        notUsed++;
        continue;
      }
      if (!skipIds.empty() && skipIds.count(o.pointId) > 0) {
        skippedId++;
        continue;
      }
      const Frame& fr = frames[frame];
      if (fr.timestampUs < 0) {
        offRig++;
        continue;
      }
      if (o.cameraIndex >= static_cast<int>(cameras.size()) || ((fr.skipCameras >> o.cameraIndex) & 1u) != 0) {
        skippedCamera++;
        continue;
      }
      o.captureTimestampUs = fr.timestampUs;
      o.projectionBaseRes = Eigen::Vector2f(static_cast<float>(px), static_cast<float>(py));
      o.sqrtH_BaseRes.setZero();
      r.observations.push_back(o);
      r.kinds.push_back(static_cast<int8_t>(kind));
      pixels.push_back(px);
      pixels.push_back(py);
    }
  }
  const auto& obs = r.observations;

  // the same (rig, point, camera) twice: the first row is kept
  int64_t duplicates = 0;
  {
    std::vector<int64_t> order(obs.size());
    for (size_t i = 0; i < order.size(); i++) {
      order[i] = static_cast<int64_t>(i);
    }
    const auto key = [&obs](int64_t i) {
      return std::make_tuple(obs[i].captureTimestampUs, obs[i].pointId, obs[i].cameraIndex, i);
    };
    std::sort(order.begin(), order.end(), [&](int64_t i, int64_t j) { return key(i) < key(j); });
    std::vector<char> keep(obs.size(), 1);
    for (size_t k = 1; k < order.size(); k++) {
      const auto &a = obs[order[k - 1]], &b = obs[order[k]];
      if (a.captureTimestampUs == b.captureTimestampUs && a.pointId == b.pointId && a.cameraIndex == b.cameraIndex) {
        keep[order[k]] = 0;
        duplicates++;
      }
    }
    if (duplicates > 0) {
      compact(r, pixels, keep);
    }
  }

  // points seen in too few key rigs
  int64_t shortTracks = 0;
  if (s.minRigs > 1) {
    std::vector<std::pair<int64_t, int64_t>> idRig(obs.size());
    for (size_t i = 0; i < obs.size(); i++) {
      idRig[i] = {obs[i].pointId, obs[i].captureTimestampUs};
    }
    std::sort(idRig.begin(), idRig.end());
    idRig.erase(std::unique(idRig.begin(), idRig.end()), idRig.end());
    std::unordered_set<int64_t> good;
    for (size_t i = 0, j = 0; i < idRig.size(); i = j) {
      while (j < idRig.size() && idRig[j].first == idRig[i].first) {
        j++;
      }
      if (j - i >= static_cast<size_t>(s.minRigs)) {
        good.insert(idRig[i].first);
      }
    }
    std::vector<char> keep(obs.size());
    for (size_t i = 0; i < obs.size(); i++) {
      keep[i] = good.count(obs[i].pointId) > 0;
      shortTracks += !keep[i];
    }
    compact(r, pixels, keep);
  }

  const size_t numLogObservations = r.observations.size();
  std::vector<double> tieSigma;
  if (!s.ties.empty()) {
    for (const auto& o : r.observations) {
      if (o.pointId >= kTiePointIdBase) {
        throw std::runtime_error("raw observation log: point ids collide with those given to the tie tracks");
      }
    }
    readTies(s, cameras.size(), frames, r, pixels, tieSigma);
  }

  // weights
  {
    std::vector<double> scale;
    for (const auto& cam : cameras) {
      scale.push_back(cam.weight * s.idealFocal / s.sigmaPx);
    }
    const size_t n = r.observations.size(), numThreads = std::max(1, s.numThreads);
    std::vector<std::thread> threads;
    for (size_t t = 0; t < numThreads; t++) {
      threads.emplace_back([&, t]() {
        for (size_t i = n * t / numThreads; i < n * (t + 1) / numThreads; i++) {
          auto& o = r.observations[i];
          const double rowScale =
              i < numLogObservations ? scale[o.cameraIndex] : s.idealFocal / tieSigma[i - numLogObservations];
          o.sqrtH_BaseRes = sqrtInformation(cameras[o.cameraIndex], pixels[2 * i], pixels[2 * i + 1], rowScale);
        }
      });
    }
    for (auto& t : threads) {
      t.join();
    }
  }

  std::cout << "Raw observation log: " << s.log.string() << ": " << rows << " rows (code 0: " << byCode[0]
            << ", 1: " << byCode[1] << ", 2: " << byCode[2] << ", 3: " << byCode[3] << ", 4: " << byCode[4]
            << "); left out, in this order: " << notUsed << " not used" << (s.usedOnly ? "" : " (not asked for)")
            << ", " << skippedId << " of the " << skipIds.size() << " ids to skip, " << offRig
            << " at frames that are no key rig, " << skippedCamera << " of a camera without image or model, "
            << duplicates << " duplicates, " << shortTracks << " of points in fewer than " << s.minRigs
            << " key rigs; " << numLogObservations << " observations" << std::endl;
  return r;
}

} // namespace visual_inertial_ba
