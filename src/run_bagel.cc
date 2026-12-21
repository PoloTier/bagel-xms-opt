//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: run_bagel.cc
// Copyright (C) 2009 Quantum Simulation Technologies, Inc.
//
// Author: Toru Shiozaki <shiozaki@qsimulate.com>
// Maintainer: QSimulate
//
// This file is part of the BAGEL package.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//

#include <sstream>
#include <typeinfo>
#include <src/bagel.h>
#include <src/global.h>
#include <src/pt2/mp2/mp2grad.h>
#include <src/grad/force.h>
#include <src/grad/hess.h>
#include <src/opt/optimize.h>
#include <src/wfn/localization.h>
#include <src/wfn/dyson.h>
#include <src/asd/construct_asd.h>
#include <src/asd/orbital/construct_asd_orbopt.h>
#include <src/asd/dmrg/rasd.h>
#include <src/wfn/molden_to_ref.h>
#include <src/asd/multisite/multisite.h>
#include <src/util/archive.h>
#include <src/util/io/moldenout.h>
#include <src/util/namd/namd_session.h>
#include <src/util/parallel/xms_memory_trace.h>
#include <src/df/ao_panels.h>

using namespace std;
using namespace bagel;

namespace bagel { namespace impl {
  void run_bagel_(shared_ptr<const PTree> idata);
} }


void bagel::run_bagel_from_input(const string& input) {
  static_variables();
  auto idata = make_shared<const PTree>(input);
  impl::run_bagel_(idata);
}


void bagel::run_bagel_from_json(const string& input) {
  static_variables();
  stringstream ss; ss << input;
  auto idata = make_shared<const PTree>(ss);
  impl::run_bagel_(idata);
}


void bagel::impl::run_bagel_(shared_ptr<const PTree> idata) {

  print_header();

  const auto keys = idata->get_child("bagel");
  xms_memory::Session memory(idata->get_child_optional("xms_memory"), keys);

  shared_ptr<const Geometry> geom;
  shared_ptr<const Reference> ref;
  shared_ptr<Dimer> dimer;

  map<string, shared_ptr<const void>> saved;
  bool dodf = true;
  bool dofmm = false;

  // Optional process-scoped NAMD warm-start context for multi-block JSON or file-based
  // load_ref (continue_geom: false) / save_ref workflows (strict 原子随动轨道传递).
  unique_ptr<namd::WarmStartContext> file_namd_ctx;
  unique_ptr<namd::ScopedWarmStartContext> file_namd_guard;
  string file_namd_history_path;

  // timer for each method
  Timer timer(-1);

  auto dispatch_method_block = [&](const shared_ptr<const PTree>& itree,
                                   shared_ptr<const Geometry>& cur_geom,
                                   shared_ptr<const Reference>& cur_ref) {
    const string title = to_lower(itree->get<string>("title", ""));
    if (title.empty()) throw runtime_error("title is missing in one of the input blocks");

    if (title == "namd_config") {
      auto ncfg = namd::parse_namd_config(itree, /*default_enabled=*/true);
      file_namd_guard.reset();
      file_namd_ctx.reset(new namd::WarmStartContext(ncfg));
      file_namd_guard.reset(new namd::ScopedWarmStartContext(file_namd_ctx.get()));
      file_namd_history_path = ncfg.history_file;
      if (!file_namd_history_path.empty())
        file_namd_ctx->load_history_file(file_namd_history_path, cur_geom);
      return;
    }

    if (title == "molecule") {
      cur_geom = cur_geom ? make_shared<Geometry>(*cur_geom, itree) : make_shared<Geometry>(itree);
      if (itree->get<bool>("restart", false))
        cur_ref.reset();
      if (cur_ref) {
        const bool plain_real_ref = (cur_ref->coeff() != nullptr) && (typeid(*cur_ref) == typeid(Reference));
        const bool is_unrestricted = (cur_ref->coeffB() != nullptr);
        if (auto* nctx = namd::active_context()) {
          if (plain_real_ref && !is_unrestricted) {
            nctx->commit_step();
            const double dt_fs = itree->get<double>("dt_fs", 0.5);
            nctx->begin_step(-1, dt_fs);
            const auto pred = nctx->predict_orbitals_for_geometry(cur_geom, dt_fs);
            if (pred.success && pred.C_pred) {
              const int nv = static_cast<int>(pred.C_pred->mdim()) - cur_ref->nclosed() - cur_ref->nact();
              cur_ref = make_shared<Reference>(cur_geom, pred.C_pred, cur_ref->nclosed(), cur_ref->nact(),
                                               max<int>(0, nv), cur_ref->energy());
            } else if (cur_ref->geom() && namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom)) {
              cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
            } else {
              cur_ref = cur_ref->project_coeff(cur_geom);
            }
          } else if (plain_real_ref && cur_ref->geom() &&
                     namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom)) {
            cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
          } else {
            cur_ref = cur_ref->project_coeff(cur_geom);
          }
        } else if (plain_real_ref && cur_ref->geom() &&
                   namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom)) {
          cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
        } else {
          cur_ref = cur_ref->project_coeff(cur_geom);
        }
      }
      if (!itree->get<string>("molden_file", "").empty())
        cur_ref = molden_to_ref(cur_geom, itree);
      return;
    }

    if (!cur_geom) {
      if (title != "continue" && !(title == "relsmith" && itree->get<string>("method", "") == "continue") && title != "load_ref")
        throw runtime_error("molecule block is missing");
    } else {
      if (!itree->get<bool>("df",true)) dodf = false;
      if (dodf && !cur_geom->df() && !cur_geom->do_periodic_df() && !dofmm) throw runtime_error("It seems that DF basis was not specified in molecule block");
    }

    if ((title == "smith" || title == "relsmith" || title == "fci") && cur_ref == nullptr)
      if (itree->get<string>("method", "") != "continue")
        throw runtime_error(title + " needs a reference");

    if (title == "optimize") {

      auto opt = make_shared<Optimize>(itree, cur_geom, cur_ref);
      opt->compute();
      cur_ref = opt->conv_to_ref();
      cur_geom = opt->geometry();

    } else if (title == "forces" || title == "force" || title == "nacme" || title == "dgrad") {
      // "forces" does many force calculations at once (SA-CASSCF and MS-CASPT2)

      auto force = make_shared<Force>(itree, cur_geom, cur_ref);
      force->compute();
      cur_ref = force->conv_to_ref();

    } else if (title == "hessian") {

      auto hess = make_shared<Hess>(itree, cur_geom, cur_ref);
      hess->compute();
      cur_ref = hess->conv_to_ref();

#ifndef DISABLE_SERIALIZATION
    } else if (title == "load_ref") {
      const string name = itree->get<string>("file", "reference");
      if (name == "") throw runtime_error("Please provide a filename for the Reference object to be read.");
      IArchive archive(name);
      shared_ptr<Reference> ptr;
      archive >> ptr;
      cur_ref = shared_ptr<Reference>(ptr);
      if (itree->get<bool>("continue_geom", true)) {
        cout << endl << "  Using the geometry in the archive file " << endl << endl;
        cur_geom = cur_ref->geom();
      } else {
        if (!cur_geom)
          throw runtime_error("load_ref with continue_geom=false requires a prior molecule block");
        // Strict 原子随动轨道传递 / load_ref (continue_geom: false)
        const bool plain_real_ref = cur_ref && (cur_ref->coeff() != nullptr) && (typeid(*cur_ref) == typeid(Reference));
        const bool is_unrestricted = cur_ref && (cur_ref->coeffB() != nullptr);
        const bool has_namd_node = (itree->get_child_optional("namd") != nullptr) ||
                                   itree->get<bool>("load_namd_history", false);
        if (has_namd_node && plain_real_ref && !is_unrestricted) {
          namd::ScopedForbidCrossGeometryOverlap forbid_guard;
          auto ncfg = namd::parse_namd_config(itree, /*default_enabled=*/true);
          if (ncfg.history_file.empty())
            ncfg.history_file = name + ".namd_history";
          file_namd_guard.reset();
          file_namd_ctx.reset(new namd::WarmStartContext(ncfg));
          file_namd_guard.reset(new namd::ScopedWarmStartContext(file_namd_ctx.get()));
          file_namd_history_path = ncfg.history_file;
          const bool explicit_no_load = itree->get_child_optional("load_namd_history") &&
                                        !itree->get<bool>("load_namd_history", true);
          const bool loaded_hist = explicit_no_load
              ? false
              : file_namd_ctx->load_history_file(file_namd_history_path, cur_ref->geom());
          if (!loaded_hist || file_namd_ctx->history_size() == 0)
            file_namd_ctx->seed_from_reference(cur_ref, 0.0);
          const double dt_fs = itree->get<double>("dt_fs", 0.5);
          file_namd_ctx->begin_step(-1, dt_fs);
          const auto pred = file_namd_ctx->predict_orbitals_for_geometry(cur_geom, dt_fs);
          cout << endl << "  Using 原子随动轨道传递 / load_ref (continue_geom: false): "
               << pred.method_used << " (k=" << pred.used_frames
               << ", sigma_min_a=" << fixed << setprecision(5) << pred.sigma_min_active
               << ", cross_ovlp_calls=" << namd::cross_geometry_overlap_call_count() << ")"
               << defaultfloat << endl << endl;
          if (pred.success && pred.C_pred) {
            const int nv = static_cast<int>(pred.C_pred->mdim()) - cur_ref->nclosed() - cur_ref->nact();
            cur_ref = make_shared<Reference>(cur_geom, pred.C_pred, cur_ref->nclosed(), cur_ref->nact(),
                                             max<int>(0, nv), cur_ref->energy());
          } else if (cur_ref->geom() && namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom)) {
            cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
          } else {
            cur_ref = cur_ref->project_coeff(cur_geom);
          }
        } else {
          cout << endl << "  Using the coefficient projected to the input geometry (原子随动轨道传递 / load_ref continue_geom: false)" << endl << endl;
          if (plain_real_ref && cur_ref->geom() && namd::geometries_atom_following_compatible(*cur_ref->geom(), *cur_geom))
            cur_ref = cur_ref->project_coeff_atomic_following(cur_geom);
          else
            cur_ref = cur_ref->project_coeff(cur_geom);
        }
      }
      if (itree->get<bool>("extract_average_rdms", false)) {
        vector<int> rdm_states = itree->get_vector<int>("rdm_state");
        cur_ref = cur_ref->extract_average_rdm(rdm_states);
      }

    } else if (title == "save_ref") {
      const string name = itree->get<string>("file", "reference");
      OArchive archive(name);
      archive << cur_ref;
      const bool explicit_no_save = itree->get_child_optional("save_namd_history") &&
                                    !itree->get<bool>("save_namd_history", true);
      const bool save_hist = !explicit_no_save &&
                             ((itree->get_child_optional("namd") != nullptr) ||
                              itree->get<bool>("save_namd_history", false) ||
                              (file_namd_ctx != nullptr));
      if (save_hist) {
        if (!file_namd_ctx) {
          auto ncfg = namd::parse_namd_config(itree, /*default_enabled=*/true);
          file_namd_ctx.reset(new namd::WarmStartContext(ncfg));
          file_namd_guard.reset(new namd::ScopedWarmStartContext(file_namd_ctx.get()));
        }
        file_namd_ctx->commit_step();
        if (file_namd_ctx->history_size() == 0 && cur_ref && cur_ref->geom() && cur_ref->coeff())
          file_namd_ctx->seed_from_reference(cur_ref, 0.0);
        string hpath = file_namd_history_path;
        if (auto nsub = itree->get_child_optional("namd"))
          hpath = nsub->get<string>("history_file", hpath);
        if (hpath.empty())
          hpath = name + ".namd_history";
        file_namd_ctx->save_history_file(hpath);
      }
#endif
    } else if (title == "dimerize") { // dimerize forms the dimer object, does a scf calculation, and then localizes
      const string form = itree->get<string>("form", "displace");
      if (form == "d" || form == "disp" || form == "displace") {
        if (static_cast<bool>(cur_ref))
          dimer = make_shared<Dimer>(itree, cur_ref);
        else
          throw runtime_error("dimerize needs a reference calculation (for now)");
      } else if (form == "r" || form == "refs") {
        vector<shared_ptr<const Reference>> dimer_refs;
        auto units = itree->get_vector<string>("refs", 2);
        for (auto& ikey : units) {
          auto tmp = saved.find(ikey);
          if (tmp == saved.end()) throw runtime_error(string("No reference found with name: ") + ikey);
          else dimer_refs.push_back(static_pointer_cast<const Reference>(tmp->second));
        }

        dimer = make_shared<Dimer>(itree, dimer_refs.at(0), dimer_refs.at(1));
      } else if (form == "linked") {
        dimer = make_shared<Dimer>(itree, cur_ref, /*linked=*/true);
      }

      dimer->scf(itree);

      cur_geom = dimer->sgeom();
      cur_ref = dimer->sref();
    } else if (title == "asd") {
      auto asd = construct_ASD(itree, dimer);
      asd->compute();
    } else if (title == "asd_orbitaloptimize" || title == "asd_orbopt") {
      auto asd = construct_ASD_OrbOpt(itree, dimer);
      asd->compute();
      cur_ref = dimer->sref();
    } else if (title == "multisite") {
      auto multisite = make_shared<MultiSite>(itree, cur_ref);
      cur_ref = multisite->mref();
    } else if (title == "asd_dmrg") {
      auto asd_dmrg = make_shared<RASD>(itree, cur_ref);
      asd_dmrg->project_active();
      asd_dmrg->sweep();
      cur_ref = asd_dmrg->sref();
    } else if (title == "localize") {
      if (cur_ref == nullptr) throw runtime_error("Localize needs a reference");
      if (cur_ref->coeffB()) throw runtime_error("Localize is not implemented for UHF/ROHF");

      string localizemethod = itree->get<string>("algorithm", "pm");
      shared_ptr<OrbitalLocalization> localization;
      if (localizemethod == "region") {
        localization = make_shared<RegionLocalization>(itree, cur_ref);
      }
      else if (localizemethod == "pm" || localizemethod == "pipek" || localizemethod == "mezey" || localizemethod == "pipek-mezey")
        localization = make_shared<PMLocalization>(itree, cur_ref);
      else throw runtime_error("Unrecognized orbital localization method");

      shared_ptr<const Coeff> new_coeff = make_shared<const Coeff>(*localization->localize());
      cur_ref = make_shared<const Reference>(*cur_ref, new_coeff);

    } else if (title == "print") {

      const bool orbitals = itree->get<bool>("orbitals", false);
      const bool vibration = itree->get<bool>("vibration", false);
      const string out_file = itree->get<string>("file", "out.molden");

      if (mpi__->rank() == 0) {
        MoldenOut mfs(out_file);
        mfs << cur_geom;
        if (orbitals || vibration) mfs << cur_ref;
      }
    } else if (title == "dyson") {
      shared_ptr<DysonOrbitals> dyson = make_shared<DysonOrbitals>(itree);
      dyson->compute();
      dyson->print_results();
      dyson->write_molden();
    } else {
      // otherwise, they are considered single point energy calculation
      tie(ignore, cur_ref) = get_energy(title, itree, cur_geom, cur_ref);
    }
  };

  for (auto& itree : *keys) {

    const string title = to_lower(itree->get<string>("title", ""));
    if (title.empty()) throw runtime_error("title is missing in one of the input blocks");

    if (title == "namd_session") {
      namd::run_persistent_namd_session(itree, geom, ref, dispatch_method_block);
    } else if (title == "namd_self_test") {
      namd::run_namd_self_test(itree);
    } else {
      try {
        dispatch_method_block(itree, geom, ref);
      } catch (const xms_memory::DryRunComplete&) {
        break;
      }
    }

    // Save functionality
    string saveref = itree->get<string>("saveref", "");
    if (saveref != "") { saved.insert(make_pair(saveref, static_pointer_cast<const void>(ref))); }

    cout << endl;
    mpi__->barrier();
    timer.tick_print("Method: " + title);
    cout << endl;

  }

  if (xms_memory::enabled()) {
    if (geom) {
      if (const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(geom->df().get()))
        panels->print_stats();
    }
    saved.clear();
    ref.reset();
    geom.reset();
    memory.finish();
  }
  print_footer();
}

