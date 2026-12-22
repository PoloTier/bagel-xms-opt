// SPDX-License-Identifier: GPL-3.0-or-later
// CPU benchmark only. Freeze a converged CASSCF coefficient matrix per case,
// rebuild the CI at fixed orbitals and check every reference energy on replay.
#include <src/global.h>
#include "xr_gram.h"
#include <src/mat1e/overlap.h>
#include <src/multi/casscf/cassecond.h>
#include <src/scf/hf/fock.h>
#include <src/scf/hf/rhf.h>
#include <src/wfn/active_guess/active_guess.h>
#include <src/util/parallel/xms_memory_trace.h>
#ifndef COMPILE_SMITH
#error "xms-cpu requires a BAGEL build with SMITH"
#endif
#include <src/multi/casscf/casnoopt.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/namd/atomic_following_transport.h>
#include "cpu_mode.h"
#include <src/grad/gradeval.h>
#include <src/smith/smith.h>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <stdexcept>

using namespace bagel;
using namespace std;
using Tree = shared_ptr<const PTree>;
using Clock = chrono::steady_clock;

static void report(const string& label, Clock::time_point start) {
  cout << "BENCH8_TIME " << label << " " << defaultfloat << setprecision(12)
       << chrono::duration<double>(Clock::now() - start).count() << endl;
}

static shared_ptr<const Reference> start_ref(Tree hf, Tree targets, shared_ptr<const Geometry> geom,
                                              double& rhf_energy) {
  auto t = Clock::now();
  shared_ptr<const Reference> ref;
  {
    RHF solver(hf, geom);
    solver.compute();
    ref = solver.conv_to_ref();
  }
  rhf_energy = ref->energy(0);
  if (!isfinite(rhf_energy)) throw runtime_error("nonfinite RHF energy");
  report("RHF", t);
  t = Clock::now();
  // The release RHF does not expose the final Fock or throw on maxiter.
  const int occ = ref->nclosed();
  const Fock<1> f(geom, ref->hcore(), nullptr, ref->coeff()->slice(0, occ), false, true);
  const auto d = ref->coeff()->form_density_rhf(occ);
  const Overlap s(geom);
  const double rms = (f * *d * s - s * *d * f).rms();
  if (!(rms < hf->get<double>("thresh"))) throw runtime_error("RHF did not converge");
  auto guess = active_guess::generate(*targets, *ref, f);
  report("Fock_and_active_guess", t);
  return guess;
}

static void print_cas(double rhf, const vector<double>& energies) {
  cout << defaultfloat << setprecision(17) << "BENCH8 " << rhf;
  for (double e : energies) cout << " " << e;
  cout << endl;
}

static void write_energies(const string& path, const vector<double>& values, size_t expected) {
  if (values.size() != expected) throw runtime_error("unexpected root count in " + path);
  ofstream out;
  out.exceptions(ios::badbit | ios::failbit);
  out.open(path);
  for (double x : values) {
    if (!isfinite(x)) throw runtime_error("nonfinite value in " + path);
    out << setprecision(17) << x << '\n';
  }
  out.close();
}

static void write_vector(const string& path, const GradFile& g, size_t atoms) {
  if (g.ndim() != 3 || g.mdim() != atoms) throw runtime_error("unexpected shape in " + path);
  ofstream out;
  out.exceptions(ios::badbit | ios::failbit);
  out.open(path);
  out << "0 1 2\n" << setprecision(17);
  for (size_t i = 0; i < atoms; ++i) {
    out << i;
    for (size_t j = 0; j < 3; ++j) {
      const double x = g.element(j,i);
      if (!isfinite(x)) throw runtime_error("nonfinite value in " + path);
      out << " " << x;
    }
    out << '\n';
  }
  out.close();
}

namespace {
bagel::xms_cpu::Mode calculation = bagel::xms_cpu::Mode::optimized;
}
const bagel::xms_cpu::Mode& bagel::xms_cpu::mode = calculation;


namespace {
// Convert one previous-frame Lowdin coefficient checkpoint into the same
// fixed AO coefficients for every process in a paired replay. Neither T
// nor Lambda is needed. A metric and a fixed-CI comparison follow the import.
void import_frame(const Geometry& geom, Tree args, const char* frame, const char* previous) {
  if (ifstream("orbitals.bin") || ifstream("reference.out"))
    throw runtime_error("use a new working directory for frame import");
  ifstream f;
  f.exceptions(ios::failbit|ios::badbit);
  f.open(frame,ios::binary);
  int h[4];
  f.read(reinterpret_cast<char*>(h),sizeof(h));
  const int n=h[0], m=h[1];
  if (n<=0 || n!=geom.nbasis() || m>n || h[2]!=args->get<int>("nclosed") ||
      h[3]!=args->get<int>("nact") || m<=h[2] || m-h[2]<=h[3])
    throw runtime_error("incompatible frame dimensions");
  Matrix q(n,m,true), c(n,m,true),sc(n,m,true),gram(m,m,true);
  f.read(reinterpret_cast<char*>(q.data()),sizeof(double)*size_t(n)*m);
  if (f.peek()!=char_traits<char>::eof()) throw runtime_error("trailing bytes in orbital frame");
  auto metric=namd::SameGeomMetric::build(geom,1e-8);
  dgemm_("N","N",n,m,n,1.,metric.S_inv_half->data(),n,q.data(),n,0.,c.data(),n);
  dgemm_("N","N",n,m,n,1.,metric.S->data(),n,c.data(),n,0.,sc.data(),n);
  dgemm_("T","N",m,m,n,1.,c.data(),n,sc.data(),n,0.,gram.data(),m);
  const double overlap=namd::linalg::frobenius_diff_from_identity(gram);
  if (!std::isfinite(overlap)) throw runtime_error("nonfinite input frame");
  if (overlap>1.e-11) {
    Matrix inv,orth(n,m,true);
    if (!namd::linalg::sym_inv_sqrt(gram,inv,1.e-12)) throw runtime_error("invalid frame metric");
    dgemm_("N","N",n,m,m,1.,c.data(),n,inv.data(),m,0.,orth.data(),n);
    c=std::move(orth);
  }
  const int ns=args->get<int>("nstate");
  vector<double> energies(ns);
  ifstream old(previous);
  for (double& e:energies)
    if (!(old>>e) || !std::isfinite(e)) throw runtime_error("missing previous CAS energies");
  old>>ws;
  if (!old.eof()) throw runtime_error("unexpected states in previous CAS energies");
  const int hdr[]={n,h[2],h[3],m-h[2]-h[3],ns};
  ofstream out;
  out.exceptions(ios::badbit|ios::failbit);
  out.open("orbitals.bin",ios::binary);
  out.write(reinterpret_cast<const char*>(hdr),sizeof(hdr));
  out.write(reinterpret_cast<const char*>(c.data()),sizeof(double)*size_t(n)*m);
  out.close();
  write_energies("reference.out",energies,ns);
  cout<<"XR_IMPORTED_FRAME n="<<n<<" m="<<m<<" before="<<setprecision(16)<<overlap<<endl;
}

void save_seed(const Reference& ref, double rhf) {
  const int h[] = {int(ref.geom()->nbasis()),ref.nclosed(),ref.nact(),ref.nvirt(),ref.nstate()};
  const int nmo=h[1]+h[2]+h[3];
  if (ref.coeff()->ndim()!=h[0] || ref.coeff()->mdim()!=nmo || !isfinite(rhf))
    throw runtime_error("unexpected CASSCF coefficient shape");
  ofstream f;
  f.exceptions(ios::failbit|ios::badbit);
  f.open("orbitals.bin",ios::binary);
  f.write(reinterpret_cast<const char*>(h),sizeof(h));
  f.write(reinterpret_cast<const char*>(ref.coeff()->data()),sizeof(double)*h[0]*nmo);
  f.close();
  write_energies("reference.out",ref.energy(),h[4]);
  write_energies("RHF.out",{rhf},1);
}

shared_ptr<const Reference> load_seed(shared_ptr<const Geometry> geom, Tree args) {
  int h[5];
  ifstream f;
  f.exceptions(ios::failbit|ios::badbit);
  f.open("orbitals.bin",ios::binary);
  f.read(reinterpret_cast<char*>(h),sizeof(h));
  if (h[0]!=geom->nbasis() || h[1]!=args->get<int>("nclosed") || h[2]!=args->get<int>("nact") ||
      h[3]<1 || h[3]>h[0]-h[1]-h[2] || h[4]!=args->get<int>("nstate"))
    throw runtime_error("incompatible CASSCF reference");
  const int m=h[1]+h[2]+h[3];
  Matrix mo(h[0],m,true);
  f.read(reinterpret_cast<char*>(mo.data()),sizeof(double)*h[0]*m);
  if (f.peek()!=char_traits<char>::eof()) throw runtime_error("trailing orbitals");
  const Overlap s(geom);
  Matrix metric(m,m,true), sc(h[0],m,true);
  dgemm_("N","N",h[0],m,h[0],1.,s.data(),h[0],mo.data(),h[0],0.,sc.data(),h[0]);
  dgemm_("T","N",m,m,h[0],1.,mo.data(),h[0],sc.data(),h[0],0.,metric.data(),m);
  double err=0.;
  for(int j=0;j<m;++j) for(int i=0;i<m;++i) {
    const double d=metric.element(i,j)-(i==j ? 1. : 0.);
    err+=d*d;
  }
  err=sqrt(err);
  if (!isfinite(err) || err>1.e-7) throw runtime_error("orbitals do not match AO metric");
  cout<<"XR_REFERENCE ao="<<h[0]<<" aux="<<geom->naux()<<" closed="<<h[1]<<" active="<<h[2]
      <<" virtual="<<h[3]<<" states="<<h[4]<<" ortho="<<setprecision(16)<<err<<endl;
  return make_shared<Reference>(geom,make_shared<Coeff>(move(mo)),h[1],h[2],h[3]);
}

void check_cas(const vector<double>& cas,int n) {
  ifstream f("reference.out");
  if (cas.size()!=size_t(n)) throw runtime_error("unexpected state count");
  double delta=0.;
  for(double e: cas) {
    double ref;
    if(!(f>>ref) || !isfinite(e) || !isfinite(ref)) throw runtime_error("invalid reference");
    delta=max(delta,abs(e-ref));
  }
  f>>ws;
  if(!f.eof() || delta>1.e-7) throw runtime_error("wrong fixed-orbital CI energies");
  cout<<"REFERENCE_MAX_DELTA "<<setprecision(17)<<delta<<endl;
  write_energies("CASSCF.out",cas,n);
}
} // namespace

int main(int argc,char** argv) try {
  const auto start=Clock::now();
  // The two diagnostic modes replay identical input and orbitals.
  if (argc == 4 && (string(argv[1]) == "--reference" || string(argv[1]) == "--verify")) {
    calculation = string(argv[1]) == "--reference" ? xms_cpu::Mode::reference : xms_cpu::Mode::verify;
    --argc;
    ++argv;
    if (string(argv[1]) != "energy" && string(argv[1]) != "force")
      throw runtime_error("diagnostic modes require energy or force");
  }
  const bool importing=argc==5 && string(argv[1])=="import";
  if (argc!=3 && !importing)
    throw runtime_error("usage: xms-cpu [--reference|--verify] energy|force input.json, seed input.json, or import input.json FRAME PREVIOUS_CAS");
  const bool seed=string(argv[1])=="seed", energy=importing || string(argv[1])=="energy";
  if (!seed && !energy && string(argv[1])!="force") throw runtime_error("invalid replay mode");
  static_variables();
  const PTree input{string(argv[2])};
  auto blocks=input.get_child("bagel");
  if (mpi__->size()!=1 || blocks->size()!=4) throw runtime_error("one rank, bench8 format, full virtual space required");
  auto it=blocks->begin();
  const auto mol=*it, hf=*++it, targets=*++it, task=*++it;
  if (mol->get<string>("title")!="molecule" || mol->get_child_optional("gpu") ||
      hf->get<string>("title")!="hf" || targets->get<string>("title")!="active_guess" ||
      task->get<string>("title")!="forces" || task->get<bool>("numerical",false) ||
      task->get_child("method")->size()!=1 || task->get_child("grads")->size()!=1)
    throw runtime_error("expected single-target CPU analytic gradient input");
  const auto args=make_shared<PTree>(**task->get_child("method")->begin());
  const auto smith=args->get_child("smith");
  const auto job=*task->get_child("grads")->begin();
  const int ns=args->get<int>("nstate"), target=job->get<int>("target");
  if (job->get<string>("title")!="force" || !job->get<bool>("ciderivative") || target<0 || target>=ns ||
      args->get<string>("title")!="caspt2" || ns<2 || args->get<int>("nspin") ||
      args->get<int>("charge")!=hf->get<int>("charge") || args->get<int>("nclosed")<0 ||
      args->get<int>("nact")!=targets->get<int>("nact") || args->get<int>("nact")<1 ||
      args->get<string>("ci_basis")!="csf" || args->get<string>("smith_opt.aibj_stream")!="on" ||
      !smith->get<bool>("frozen") || !smith->get<bool>("sssr") || !smith->get<bool>("shift_imag") ||
      !smith->get<bool>("ms") || !smith->get<bool>("xms") || smith->get<int>("nfrozenvirt",0) ||
      args->get<int>("smith_opt.aibj_pno_rank",0) || !smith->get<bool>("convergence_throw",true))
    throw runtime_error("expected streamed, untruncated singlet SS-SR XMS-CASPT2");
  auto plan=make_shared<PTree>();
  plan->push_back(make_shared<PTree>(*mol));
  plan->push_back(make_shared<PTree>(*hf));
  if (!seed) {
    args->put("algorithm","noopt");
    args->put("canonical",false);
  }
  if (seed || energy) {
    args->put("title","casscf");
    args->put("_gradient",false);
    args->erase("smith"); args->erase("grad_opt");
    plan->push_back(args);
    { // Use the same memory plan when stopping just after the reference.
      smith->put("title","smith");
      smith->put("_grad",false); smith->put("_hyperfine",false);
      smith->put("ci_basis","csf"); smith->put("csf_table",args->get<string>("csf_table"));
      if (!smith->get_child_optional("smith_opt")) smith->add_child("smith_opt",args->get_child("smith_opt"));
      plan->push_back(smith);
    }
  } else {
    args->put("_gradient",true);
    plan->push_back(make_shared<PTree>(*task));
  }
  xms_memory::Session session(input.get_child_optional("xms_memory"),plan);
  ::bagel::xr_gram::Scope integrals;
  {
    auto t=Clock::now();
    auto geom=make_shared<Geometry>(mol);
    if (geom->nele()-hf->get<int>("charge")!=2*args->get<int>("nclosed")+targets->get<int>("nelec"))
      throw runtime_error("electron count mismatch");
    report("geometry",t);
    if (seed || energy) {
      native_csf::Context context;
      context.table_path=args->get<string>("csf_table");
      native_csf::TargetScope scope(&context);
      if (seed) {
        double rhf;
        const auto guess=start_ref(hf,targets,geom,rhf);
        t=Clock::now();
        CASSecond solver(active_guess::casscf_input(*args,*guess),geom,guess);
        solver.compute();
        auto ref=solver.conv_to_ref();
        report("CASSCF",t);
        save_seed(*ref,rhf);
        print_cas(rhf,ref->energy());
      } else {
        if (importing) import_frame(*geom,args,argv[3],argv[4]);
        auto guess=load_seed(geom,args);
        t=Clock::now();
        shared_ptr<const Reference> ref;
        {
          CASNoopt solver(args,geom,guess);
          solver.compute();
          ref=solver.conv_to_ref();
        }
        guess.reset();
        report("fixed_CI",t);
        check_cas(ref->energy(),ns);
        if (!importing) {
          t=Clock::now();
          Smith solver(smith,geom,ref);
          if (solver.algo()->info()->grad() || solver.algo()->info()->nfrozenvirt())
            throw runtime_error("unexpected energy setup");
          solver.compute();
          report("XMS",t);
          write_energies("PT2_ENERGY.out",solver.algo()->energyvec(),ns);
        }
      }
    } else {
      auto guess=load_seed(geom,args);
      t=Clock::now();
      GradEval<CASPT2Grad> evaluator(args,geom,guess);
      guess.reset();
      report("fixed_CI_and_XMS",t);
      check_cas(evaluator.ref()->energy(),ns);
      write_energies("PT2_ENERGY.out",evaluator.energyvec(),ns);
      t=Clock::now();
      if (xms_memory::enabled()) {
        xms_memory::replan("targets",-1,-1,-1,-1,-1,1);
        xms_memory::target(0,target,target);
      }
      const auto result=evaluator.compute("force",make_shared<const GradInfo>(job));
      if (!result) throw runtime_error("missing gradient");
      write_vector("FORCE_"+to_string(target)+".out",*result,geom->natom());
      report("response",t);
    }
  }
  session.finish();
  report("total",start);
  cout<<"XR_CROSS_DONE "<<argv[1]<<endl;
  return 0;
} catch (const exception& e) {
  cerr<<"XR_CROSS_FAILURE "<<e.what()<<endl;
  return 1;
}
