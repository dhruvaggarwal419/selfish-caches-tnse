// Packet-level model of the cache-refresh game, for the TNSE revision.
//
// Topology:   N cache nodes --p2p--> router --bottleneck p2p--> origin server
//             the N caches also sit on one CSMA LAN that carries shared copies
//
// The rate limit is a real token-bucket queue disc on the bottleneck, so
// requests meet queueing delay and tail drops rather than an independent coin
// flip.  Each cache sends requests as a Poisson process, the server answers
// with the current version number, and a cache that learns a new version
// forwards it to each peer with probability s over the LAN.
//
// Output (one line of CSV on stdout): measured mean version age per cache,
// request counts, acceptance ratio and mean response delay.

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/csma-module.h"
#include "ns3/applications-module.h"
#include "ns3/traffic-control-module.h"
#include <vector>
#include <map>
#include <deque>
#include <string>
#include <utility>
#include <iostream>
#include <cstring>

// read and write wire fields with memcpy: casting uint8_t* to uint32_t* is
// undefined behaviour under strict aliasing and miscompiles at -O3
static inline uint32_t RdU32 (const uint8_t *p) { uint32_t v; std::memcpy (&v, p, 4); return v; }
static inline void     WrU32 (uint8_t *p, uint32_t v) { std::memcpy (p, &v, 4); }

using namespace ns3;

NS_LOG_COMPONENT_DEFINE ("CacheGame");

static uint32_t g_version = 0;                 // current version at the source
static std::vector<uint32_t> g_cacheVersion;   // version each cache holds
static std::vector<double>   g_ageIntegral;    // integral of version age
static std::vector<double>   g_lastUpdate;     // last time the integral was advanced
static std::vector<uint64_t> g_sent, g_recv, g_shared;
static std::vector<double>   g_delaySum;
static std::vector<Ptr<Socket>> g_reqSock, g_shareSock;
struct Pending { Address from; uint32_t owner; uint32_t ver; uint32_t stamp; };
static std::deque<Pending> g_waiting;
static bool g_stampAtArrival = true;
static std::vector<Ipv4Address> g_lanAddr;
static Ptr<ExponentialRandomVariable> g_versionRv;
static std::vector<Ptr<ExponentialRandomVariable>> g_gapRv;
static Ptr<UniformRandomVariable> g_shareRv;
static double g_s = 0.0;
static uint32_t g_N = 0;
static double g_warmup = 0.0;

// --- server-side rate limiting mechanisms realised as real queueing systems ---
static std::string g_mech = "loss";   // loss | queue | tbf
static double   g_mu = 1.0;           // service rate of the origin
static uint32_t g_K = 1;              // room in the origin, in requests
static uint32_t g_inSystem = 0;       // requests being served or waiting
static Ptr<ExponentialRandomVariable> g_serviceRv;
static uint64_t g_offered = 0, g_accepted = 0;
static Ptr<Socket> g_srvSock;

static void Accrue (uint32_t i, double now)
{
  if (now > g_warmup)
    {
      double from = std::max (g_lastUpdate[i], g_warmup);
      g_ageIntegral[i] += (g_version - g_cacheVersion[i]) * (now - from);
    }
  g_lastUpdate[i] = now;
}

static void NewVersion ()
{
  double now = Simulator::Now ().GetSeconds ();
  for (uint32_t i = 0; i < g_N; ++i) Accrue (i, now);
  g_version++;
  Simulator::Schedule (Seconds (g_versionRv->GetValue ()), &NewVersion);
}

// a cache learns version v (from the server or from a peer)
static void Learn (uint32_t i, uint32_t v)
{
  if (i >= g_N) { std::cerr << "BAD learn index " << i << std::endl; return; }
  double now = Simulator::Now ().GetSeconds ();
  Accrue (i, now);
  if (v > g_cacheVersion[i]) g_cacheVersion[i] = v;
}

static void ShareTo (uint32_t j, uint32_t v)
{
  Learn (j, v);
}

static void HandleResponse (Ptr<Socket> sock)
{
  Ptr<Packet> pkt;
  Address from;
  while ((pkt = sock->RecvFrom (from)))
    {
      uint8_t buf[12] = {0};
      if (pkt->GetSize () < 12) { std::cerr << "SHORT response " << pkt->GetSize () << std::endl; continue; }
      pkt->CopyData (buf, 12);
      uint32_t i = RdU32 (buf);                // which cache
      if (i >= g_N) { std::cerr << "BAD response index " << i << std::endl; continue; }
      uint32_t v = RdU32 (buf + 4);            // version returned
      uint32_t t = RdU32 (buf + 8);            // send time, milliseconds
      double now = Simulator::Now ().GetSeconds ();
      if (now > g_warmup) { g_recv[i]++; g_delaySum[i] += now - t / 1000.0; }
      Learn (i, v);
      for (uint32_t j = 0; j < g_N; ++j)       // forward to each peer with probability s
        {
          if (j == i) continue;
          if (g_shareRv->GetValue () < g_s)
            {
              if (now > g_warmup) g_shared[i]++;
              // one LAN packet, delivered after the LAN's own delay
              uint8_t sb[8]; WrU32 (sb, j); WrU32 (sb + 4, v);
              Ptr<Packet> sp = Create<Packet> (sb, 8);
              g_shareSock[i]->SendTo (sp, 0, InetSocketAddress (g_lanAddr[j], 9000));
            }
        }
    }
}

static void HandleShare (Ptr<Socket> sock)
{
  Ptr<Packet> pkt; Address from;
  while ((pkt = sock->RecvFrom (from)))
    {
      uint8_t buf[8] = {0};
      if (pkt->GetSize () < 8) { std::cerr << "SHORT share " << pkt->GetSize () << std::endl; continue; }
      pkt->CopyData (buf, 8);
      uint32_t j = RdU32 (buf), v = RdU32 (buf + 4);
      if (j >= g_N) { std::cerr << "BAD share index " << j << std::endl; continue; }
      ShareTo (j, v);
    }
}

// finish serving one request and send the answer
static void Serve (Address from, uint32_t owner, uint32_t arrivalVer, uint32_t stamp)
{
  uint8_t buf[12];
  WrU32 (buf, owner);
  // a real origin reads the object when it starts to serve the request; the
  // copy then needs transfer and propagation time, so it can already be stale
  // on arrival.  Stamping at departure instead is the idealised model.
  WrU32 (buf + 4, g_stampAtArrival ? arrivalVer : g_version);
  WrU32 (buf + 8, stamp);
  Ptr<Packet> resp = Create<Packet> (buf, 12);
  g_srvSock->SendTo (resp, 0, from);
  g_inSystem--;
  if (g_mech == "queue" && !g_waiting.empty ())
    {
      Pending nxt = g_waiting.front (); g_waiting.pop_front ();
      Simulator::Schedule (Seconds (g_serviceRv->GetValue ()), &Serve,
                           nxt.from, nxt.owner, nxt.ver, nxt.stamp);
    }
}

// the origin server: a real loss system, a finite queue, or (with tbf) a pass-through
// behind a token bucket queue disc on the bottleneck link
static void HandleRequest (Ptr<Socket> sock)
{
  Ptr<Packet> pkt; Address from;
  while ((pkt = sock->RecvFrom (from)))
    {
      uint8_t buf[12] = {0};
      if (pkt->GetSize () < 12) { std::cerr << "SHORT request " << pkt->GetSize () << std::endl; continue; }
      pkt->CopyData (buf, 12);
      uint32_t owner = RdU32 (buf);
      if (owner >= g_N) { std::cerr << "BAD request index " << owner << std::endl; continue; }
      uint32_t stamp = RdU32 (buf + 8);
      uint32_t arrivalVer = g_version;     // the version the origin holds right now
      if (Simulator::Now ().GetSeconds () > g_warmup) g_offered++;

      if (g_mech == "tbf")                      // policing already happened in the link
        {
          if (Simulator::Now ().GetSeconds () > g_warmup) g_accepted++;
          g_inSystem++;
          Simulator::Schedule (Seconds (0.0), &Serve, from, owner, arrivalVer, stamp);
          continue;
        }
      if (g_inSystem >= g_K)                    // no room: the request is rejected
        continue;
      if (Simulator::Now ().GetSeconds () > g_warmup) g_accepted++;
      g_inSystem++;
      if (g_mech == "loss" || g_inSystem == 1)
        Simulator::Schedule (Seconds (g_serviceRv->GetValue ()), &Serve,
                             from, owner, arrivalVer, stamp);
      else
        {
          Pending pd; pd.from = from; pd.owner = owner; pd.ver = arrivalVer; pd.stamp = stamp;
          g_waiting.push_back (pd);
        }
    }
}

static void SendRequest (uint32_t i, Ipv4Address server)
{
  double now = Simulator::Now ().GetSeconds ();
  if (now > g_warmup) g_sent[i]++;
  uint8_t buf[12];
  WrU32 (buf, i);
  WrU32 (buf + 4, 0);
  WrU32 (buf + 8, (uint32_t) (now * 1000.0));
  Ptr<Packet> p = Create<Packet> (buf, 12);
  g_reqSock[i]->SendTo (p, 0, InetSocketAddress (server, 8000));
  Simulator::Schedule (Seconds (g_gapRv[i]->GetValue ()), &SendRequest, i, server);
}

int main (int argc, char *argv[])
{
  uint32_t N = 10, seed = 1;
  double lambda = 1.0, s = 0.0, rate = 1.0, simTime = 4000.0, warm = 200.0;
  double xCommon = 1.0, xDev = -1.0;           // xDev < 0 means "no deviator"
  std::string bw = "10Mbps", lanBw = "10Mbps", delay = "5ms", lanDelay = "1ms";
  uint32_t burst = 3000;                       // token bucket burst, bytes
  std::string mech = "loss";                   // loss | queue | tbf
  uint32_t K = 1;                              // room at the origin, in requests
  bool stampAtArrival = true;

  CommandLine cmd (__FILE__);
  cmd.AddValue ("N", "number of caches", N);
  cmd.AddValue ("lambda", "version rate at the source", lambda);
  cmd.AddValue ("s", "probability a copy is forwarded to a given peer", s);
  cmd.AddValue ("rate", "token bucket rate at the server, requests per second", rate);
  cmd.AddValue ("burst", "token bucket burst in bytes", burst);
  cmd.AddValue ("mech", "rate limiter: loss, queue or tbf", mech);
  cmd.AddValue ("K", "room at the origin in requests (queue mechanism)", K);
  cmd.AddValue ("stampAtArrival", "origin reads the object on arrival, not on departure", stampAtArrival);
  cmd.AddValue ("x", "request rate of each cache", xCommon);
  cmd.AddValue ("xdev", "request rate of cache 0 if it deviates", xDev);
  cmd.AddValue ("time", "simulated seconds", simTime);
  cmd.AddValue ("warmup", "warm-up seconds that are not measured", warm);
  cmd.AddValue ("seed", "run number", seed);
  cmd.AddValue ("bw", "bottleneck bandwidth", bw);
  cmd.AddValue ("delay", "bottleneck one-way delay", delay);
  cmd.AddValue ("lanBw", "sharing LAN bandwidth", lanBw);
  cmd.AddValue ("lanDelay", "sharing LAN delay", lanDelay);
  cmd.Parse (argc, argv);

  RngSeedManager::SetSeed (12345);
  RngSeedManager::SetRun (seed);

  g_N = N; g_s = s; g_warmup = warm;
  g_mech = mech; g_mu = rate; g_K = (mech == "loss") ? 1 : K;
  g_stampAtArrival = stampAtArrival;
  g_serviceRv = CreateObject<ExponentialRandomVariable> ();
  g_serviceRv->SetAttribute ("Mean", DoubleValue (1.0 / rate));
  g_cacheVersion.assign (N, 0); g_ageIntegral.assign (N, 0.0);
  g_lastUpdate.assign (N, 0.0); g_sent.assign (N, 0); g_recv.assign (N, 0);
  g_shared.assign (N, 0); g_delaySum.assign (N, 0.0);

  NodeContainer caches; caches.Create (N);
  NodeContainer router; router.Create (1);
  NodeContainer server; server.Create (1);

  InternetStackHelper stack;
  stack.Install (caches); stack.Install (router); stack.Install (server);

  // access links: fast, so the bottleneck is the server link
  PointToPointHelper access;
  access.SetDeviceAttribute ("DataRate", StringValue ("100Mbps"));
  access.SetChannelAttribute ("Delay", StringValue ("1ms"));
  Ipv4AddressHelper addr; addr.SetBase ("10.1.0.0", "255.255.255.0");
  for (uint32_t i = 0; i < N; ++i)
    {
      NetDeviceContainer d = access.Install (caches.Get (i), router.Get (0));
      std::ostringstream net; net << "10.1." << (i + 1) << ".0";
      addr.SetBase (net.str ().c_str (), "255.255.255.0");
      addr.Assign (d);
    }

  // bottleneck to the server, policed by a token bucket: this is the rate limit
  PointToPointHelper bottleneck;
  bottleneck.SetDeviceAttribute ("DataRate", StringValue (bw));
  bottleneck.SetChannelAttribute ("Delay", StringValue (delay));
  NetDeviceContainer bd = bottleneck.Install (router.Get (0), server.Get (0));

  TrafficControlHelper tch;
  // a request packet is 12 bytes of payload plus 28 of UDP/IP header plus 2 of PPP
  uint32_t pktBytes = 12 + 28 + 2;
  std::ostringstream tbfRate; tbfRate << (uint64_t) (rate * pktBytes * 8) << "bps";
  tch.SetRootQueueDisc ("ns3::TbfQueueDisc",
                        "Burst", UintegerValue (burst),
                        "Mtu", UintegerValue (pktBytes + 100),
                        "Rate", DataRateValue (DataRate (tbfRate.str ())),
                        "PeakRate", DataRateValue (DataRate ("0bps")),
                        "MaxSize", QueueSizeValue (QueueSize ("5p")));
  // Install the token bucket only when it is the mechanism under test.  Do not
  // call TrafficControlHelper::Uninstall here: at this point no root queue disc
  // has been installed yet, and in an optimized build its assertion is compiled
  // out, so it dereferences an end() iterator and corrupts the heap.
  if (mech == "tbf") tch.Install (bd);
  addr.SetBase ("10.9.0.0", "255.255.255.0");
  Ipv4InterfaceContainer bi = addr.Assign (bd);
  Ipv4Address serverAddr = bi.GetAddress (1);

  // the sharing LAN
  CsmaHelper csma;
  csma.SetChannelAttribute ("DataRate", StringValue (lanBw));
  csma.SetChannelAttribute ("Delay", StringValue (lanDelay));
  NetDeviceContainer ld = csma.Install (caches);
  addr.SetBase ("10.8.0.0", "255.255.255.0");
  Ipv4InterfaceContainer li = addr.Assign (ld);
  for (uint32_t i = 0; i < N; ++i) g_lanAddr.push_back (li.GetAddress (i));

  Ipv4GlobalRoutingHelper::PopulateRoutingTables ();

  // sockets
  TypeId udp = UdpSocketFactory::GetTypeId ();
  g_srvSock = Socket::CreateSocket (server.Get (0), udp);
  g_srvSock->Bind (InetSocketAddress (Ipv4Address::GetAny (), 8000));
  g_srvSock->SetRecvCallback (MakeCallback (&HandleRequest));

  g_versionRv = CreateObject<ExponentialRandomVariable> ();
  g_versionRv->SetAttribute ("Mean", DoubleValue (1.0 / lambda));
  g_shareRv = CreateObject<UniformRandomVariable> ();

  for (uint32_t i = 0; i < N; ++i)
    {
      Ptr<Socket> rs = Socket::CreateSocket (caches.Get (i), udp);
      rs->Bind (InetSocketAddress (Ipv4Address::GetAny (), 7000 + i));
      rs->SetRecvCallback (MakeCallback (&HandleResponse));
      g_reqSock.push_back (rs);

      Ptr<Socket> ss = Socket::CreateSocket (caches.Get (i), udp);
      ss->Bind (InetSocketAddress (Ipv4Address::GetAny (), 9000));
      ss->SetRecvCallback (MakeCallback (&HandleShare));
      g_shareSock.push_back (ss);

      double xi = (i == 0 && xDev >= 0.0) ? xDev : xCommon;
      Ptr<ExponentialRandomVariable> rv = CreateObject<ExponentialRandomVariable> ();
      rv->SetAttribute ("Mean", DoubleValue (1.0 / std::max (xi, 1e-9)));
      g_gapRv.push_back (rv);
      Simulator::Schedule (Seconds (rv->GetValue ()), &SendRequest, i, serverAddr);
    }

  Simulator::Schedule (Seconds (g_versionRv->GetValue ()), &NewVersion);
  Simulator::Stop (Seconds (simTime));
  Simulator::Run ();

  double end = Simulator::Now ().GetSeconds ();
  for (uint32_t i = 0; i < N; ++i) Accrue (i, end);
  double span = end - warm;

  std::cout << "RESULT,N=" << N << ",lambda=" << lambda << ",s=" << s
            << ",rate=" << rate << ",x=" << xCommon << ",xdev=" << xDev
            << ",seed=" << seed;
  for (uint32_t i = 0; i < N; ++i)
    std::cout << ",age" << i << "=" << g_ageIntegral[i] / span;
  for (uint32_t i = 0; i < N; ++i)
    std::cout << ",sent" << i << "=" << g_sent[i] / span;
  for (uint32_t i = 0; i < N; ++i)
    std::cout << ",recv" << i << "=" << g_recv[i] / span;
  double dsum = 0; uint64_t rsum = 0;
  for (uint32_t i = 0; i < N; ++i) { dsum += g_delaySum[i]; rsum += g_recv[i]; }
  std::cout << ",meandelay=" << (rsum ? dsum / rsum : 0.0)
            << ",mech=" << mech
            << ",offered=" << g_offered / span
            << ",accepted=" << g_accepted / span
            << ",pacc=" << (g_offered ? (double) g_accepted / g_offered : 0.0) << std::endl;

  Simulator::Destroy ();
  return 0;
}
