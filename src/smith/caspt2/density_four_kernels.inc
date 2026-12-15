// Generated from the MSCASPT2 density Wick expansions and their consumers.
inline void add_weight(const std::size_t n, const double* w16, const double* w175, double* weight) {
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) if (n >= 4)
#endif
  for (std::size_t i5 = 0; i5 != n; ++i5) {
    for (std::size_t i4 = 0; i4 != n; ++i4) {
      for (std::size_t i3 = 0; i3 != n; ++i3) {
        for (std::size_t i2 = 0; i2 != n; ++i2) {
          for (std::size_t i1 = 0; i1 != n; ++i1) {
            for (std::size_t i0 = 0; i0 != n; ++i0) {
              weight[i0 + n*(i1 + n*(i2 + n*(i3 + n*(i4 + n*(i5)))))] += (-1.0)*w16[i1 + n*(i0 + n*(i2 + n*(i3 + n*(i5 + n*(i4)))))] + (1.0)*w175[i1 + n*(i3 + n*(i2 + n*(i5 + n*(i4 + n*(i0)))))];
            }
          }
        }
      }
    }
  }
}

inline void low_density(const std::size_t n, const double* w16, const double* w175,
                        const double* d1, const double* d2, const double* d3,
                        double* output, const int rank, const int ranks) {
  std::vector<double> trace0(n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i5 = 0; i5 != n; ++i5) {
      for (std::size_t i6 = 0; i6 != n; ++i6) {
        for (std::size_t i7 = 0; i7 != n; ++i7) {
          trace0[i7 + n*(i0)] += w16[i7 + n*(i6 + n*(i5 + n*(i6 + n*(i5 + n*(i0)))))];
        }
      }
    }
  }
  std::vector<double> trace1(n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i5 = 0; i5 != n; ++i5) {
      for (std::size_t i6 = 0; i6 != n; ++i6) {
        for (std::size_t i7 = 0; i7 != n; ++i7) {
          trace1[i7 + n*(i0)] += w16[i7 + n*(i6 + n*(i5 + n*(i5 + n*(i6 + n*(i0)))))];
        }
      }
    }
  }
  std::vector<double> trace2(n*n*n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i3 = 0; i3 != n; ++i3) {
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            trace2[i7 + n*(i6 + n*(i3 + n*(i0)))] += w16[i7 + n*(i6 + n*(i5 + n*(i5 + n*(i3 + n*(i0)))))];
          }
        }
      }
    }
  }
  std::vector<double> trace3(n*n*n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i3 = 0; i3 != n; ++i3) {
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            trace3[i7 + n*(i5 + n*(i3 + n*(i0)))] += w16[i7 + n*(i6 + n*(i5 + n*(i6 + n*(i3 + n*(i0)))))];
          }
        }
      }
    }
  }
  std::vector<double> trace4(n*n*n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i3 = 0; i3 != n; ++i3) {
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            trace4[i7 + n*(i6 + n*(i3 + n*(i0)))] += w16[i7 + n*(i6 + n*(i5 + n*(i3 + n*(i5 + n*(i0)))))];
          }
        }
      }
    }
  }
  std::vector<double> trace5(n*n*n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i2 = 0; i2 != n; ++i2) {
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            trace5[i7 + n*(i6 + n*(i2 + n*(i0)))] += w16[i7 + n*(i6 + n*(i5 + n*(i2 + n*(i5 + n*(i0)))))];
          }
        }
      }
    }
  }
  std::vector<double> trace6(n*n*n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i3 = 0; i3 != n; ++i3) {
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            trace6[i7 + n*(i5 + n*(i3 + n*(i0)))] += w16[i7 + n*(i6 + n*(i5 + n*(i3 + n*(i6 + n*(i0)))))];
          }
        }
      }
    }
  }
  std::vector<double> trace7(n*n*n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i2 = 0; i2 != n; ++i2) {
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            trace7[i7 + n*(i5 + n*(i2 + n*(i0)))] += w16[i7 + n*(i6 + n*(i5 + n*(i2 + n*(i6 + n*(i0)))))];
          }
        }
      }
    }
  }
  std::vector<double> trace8(n*n*n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i1 = 0; i1 != n; ++i1) {
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            trace8[i7 + n*(i6 + n*(i1 + n*(i0)))] += w16[i7 + n*(i6 + n*(i5 + n*(i5 + n*(i1 + n*(i0)))))];
          }
        }
      }
    }
  }
  std::vector<double> trace9(n*n*n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i1 = 0; i1 != n; ++i1) {
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            trace9[i7 + n*(i5 + n*(i1 + n*(i0)))] += w16[i7 + n*(i6 + n*(i5 + n*(i6 + n*(i1 + n*(i0)))))];
          }
        }
      }
    }
  }
  std::vector<double> trace10(n*n*n*n, 0.0);
  for (std::size_t i0 = 0; i0 != n; ++i0) {
    for (std::size_t i1 = 0; i1 != n; ++i1) {
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            trace10[i7 + n*(i6 + n*(i1 + n*(i0)))] += w175[i7 + n*(i6 + n*(i5 + n*(i5 + n*(i1 + n*(i0)))))];
          }
        }
      }
    }
  }
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) if (n >= 4)
#endif
  for (std::ptrdiff_t cell = rank; cell < static_cast<std::ptrdiff_t>(n*n); cell += ranks) {
    double sum = 0.0;
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i7 = 0; i7 != n; ++i7) {
          contribution += trace0[i7 + n*(i0)] * d2[i7 + n*(i0 + n*(i4 + n*(i3)))];
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i7 = 0; i7 != n; ++i7) {
          contribution += trace1[i7 + n*(i0)] * d2[i7 + n*(i0 + n*(i4 + n*(i3)))];
        }
      }
      sum += (2.0)*contribution;
    }
    {
      const std::size_t i6 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i7 = 0; i7 != n; ++i7) {
          contribution += trace2[i7 + n*(i6 + n*(i3 + n*(i0)))] * d1[i7 + n*(i0)];
        }
      }
      sum += (2.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            contribution += trace2[i7 + n*(i6 + n*(i3 + n*(i0)))] * d2[i7 + n*(i6 + n*(i4 + n*(i0)))];
          }
        }
      }
      sum += (2.0)*contribution;
    }
    {
      const std::size_t i5 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i7 = 0; i7 != n; ++i7) {
          contribution += trace3[i7 + n*(i5 + n*(i3 + n*(i0)))] * d1[i7 + n*(i0)];
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i5 = 0; i5 != n; ++i5) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            contribution += trace3[i7 + n*(i5 + n*(i3 + n*(i0)))] * d2[i7 + n*(i5 + n*(i4 + n*(i0)))];
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i5 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i2 = 0; i2 != n; ++i2) {
          for (std::size_t i6 = 0; i6 != n; ++i6) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += w16[i7 + n*(i6 + n*(i5 + n*(i2 + n*(i3 + n*(i0)))))] * d2[i7 + n*(i6 + n*(i2 + n*(i0)))];
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i6 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i2 = 0; i2 != n; ++i2) {
          for (std::size_t i0 = 0; i0 != n; ++i0) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += w16[i7 + n*(i6 + n*(i5 + n*(i2 + n*(i3 + n*(i0)))))] * d2[i7 + n*(i0 + n*(i2 + n*(i5)))];
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i5 = 0; i5 != n; ++i5) {
          for (std::size_t i2 = 0; i2 != n; ++i2) {
            for (std::size_t i6 = 0; i6 != n; ++i6) {
              for (std::size_t i7 = 0; i7 != n; ++i7) {
                contribution += w16[i7 + n*(i6 + n*(i5 + n*(i2 + n*(i3 + n*(i0)))))] * d3[i7 + n*(i6 + n*(i2 + n*(i5 + n*(i4 + n*(i0)))))];
              }
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i6 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i7 = 0; i7 != n; ++i7) {
          contribution += trace4[i7 + n*(i6 + n*(i3 + n*(i0)))] * d1[i7 + n*(i0)];
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            contribution += trace4[i7 + n*(i6 + n*(i3 + n*(i0)))] * d2[i7 + n*(i6 + n*(i4 + n*(i0)))];
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i6 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i2 = 0; i2 != n; ++i2) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            contribution += trace5[i7 + n*(i6 + n*(i2 + n*(i0)))] * d2[i7 + n*(i3 + n*(i2 + n*(i0)))];
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i2 = 0; i2 != n; ++i2) {
          for (std::size_t i6 = 0; i6 != n; ++i6) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += trace5[i7 + n*(i6 + n*(i2 + n*(i0)))] * d3[i7 + n*(i6 + n*(i4 + n*(i3 + n*(i2 + n*(i0)))))];
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i5 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i7 = 0; i7 != n; ++i7) {
          contribution += trace6[i7 + n*(i5 + n*(i3 + n*(i0)))] * d1[i7 + n*(i0)];
        }
      }
      sum += (2.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i0 = 0; i0 != n; ++i0) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            contribution += trace6[i7 + n*(i5 + n*(i3 + n*(i0)))] * d2[i7 + n*(i0 + n*(i4 + n*(i5)))];
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i5 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i2 = 0; i2 != n; ++i2) {
        for (std::size_t i0 = 0; i0 != n; ++i0) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            contribution += trace7[i7 + n*(i5 + n*(i2 + n*(i0)))] * d2[i7 + n*(i0 + n*(i2 + n*(i3)))];
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i5 = 0; i5 != n; ++i5) {
        for (std::size_t i2 = 0; i2 != n; ++i2) {
          for (std::size_t i0 = 0; i0 != n; ++i0) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += trace7[i7 + n*(i5 + n*(i2 + n*(i0)))] * d3[i7 + n*(i0 + n*(i2 + n*(i5 + n*(i4 + n*(i3)))))];
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i5 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i1 = 0; i1 != n; ++i1) {
          for (std::size_t i6 = 0; i6 != n; ++i6) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += w16[i7 + n*(i6 + n*(i5 + n*(i3 + n*(i1 + n*(i0)))))] * d2[i7 + n*(i6 + n*(i1 + n*(i0)))];
            }
          }
        }
      }
      sum += (2.0)*contribution;
    }
    {
      const std::size_t i6 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i1 = 0; i1 != n; ++i1) {
          for (std::size_t i5 = 0; i5 != n; ++i5) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += w16[i7 + n*(i6 + n*(i5 + n*(i3 + n*(i1 + n*(i0)))))] * d2[i7 + n*(i5 + n*(i1 + n*(i0)))];
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i1 = 0; i1 != n; ++i1) {
          for (std::size_t i5 = 0; i5 != n; ++i5) {
            for (std::size_t i6 = 0; i6 != n; ++i6) {
              for (std::size_t i7 = 0; i7 != n; ++i7) {
                contribution += w16[i7 + n*(i6 + n*(i5 + n*(i3 + n*(i1 + n*(i0)))))] * d3[i7 + n*(i6 + n*(i4 + n*(i5 + n*(i1 + n*(i0)))))];
              }
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i6 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i1 = 0; i1 != n; ++i1) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            contribution += trace8[i7 + n*(i6 + n*(i1 + n*(i0)))] * d2[i7 + n*(i3 + n*(i1 + n*(i0)))];
          }
        }
      }
      sum += (2.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i1 = 0; i1 != n; ++i1) {
          for (std::size_t i6 = 0; i6 != n; ++i6) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += trace8[i7 + n*(i6 + n*(i1 + n*(i0)))] * d3[i7 + n*(i6 + n*(i4 + n*(i3 + n*(i1 + n*(i0)))))];
            }
          }
        }
      }
      sum += (2.0)*contribution;
    }
    {
      const std::size_t i5 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i1 = 0; i1 != n; ++i1) {
          for (std::size_t i7 = 0; i7 != n; ++i7) {
            contribution += trace9[i7 + n*(i5 + n*(i1 + n*(i0)))] * d2[i7 + n*(i3 + n*(i1 + n*(i0)))];
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i1 = 0; i1 != n; ++i1) {
          for (std::size_t i5 = 0; i5 != n; ++i5) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += trace9[i7 + n*(i5 + n*(i1 + n*(i0)))] * d3[i7 + n*(i5 + n*(i4 + n*(i3 + n*(i1 + n*(i0)))))];
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i5 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i1 = 0; i1 != n; ++i1) {
          for (std::size_t i2 = 0; i2 != n; ++i2) {
            for (std::size_t i6 = 0; i6 != n; ++i6) {
              for (std::size_t i7 = 0; i7 != n; ++i7) {
                contribution += w16[i7 + n*(i6 + n*(i5 + n*(i2 + n*(i1 + n*(i0)))))] * d3[i7 + n*(i6 + n*(i2 + n*(i3 + n*(i1 + n*(i0)))))];
              }
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i6 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i0 = 0; i0 != n; ++i0) {
        for (std::size_t i1 = 0; i1 != n; ++i1) {
          for (std::size_t i5 = 0; i5 != n; ++i5) {
            for (std::size_t i2 = 0; i2 != n; ++i2) {
              for (std::size_t i7 = 0; i7 != n; ++i7) {
                contribution += w16[i7 + n*(i6 + n*(i5 + n*(i2 + n*(i1 + n*(i0)))))] * d3[i7 + n*(i3 + n*(i2 + n*(i5 + n*(i1 + n*(i0)))))];
              }
            }
          }
        }
      }
      sum += (-1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i1 = 0; i1 != n; ++i1) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i0 = 0; i0 != n; ++i0) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += trace10[i7 + n*(i6 + n*(i1 + n*(i0)))] * d3[i7 + n*(i0 + n*(i6 + n*(i1 + n*(i4 + n*(i3)))))];
            }
          }
        }
      }
      sum += (1.0)*contribution;
    }
    {
      const std::size_t i5 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i1 = 0; i1 != n; ++i1) {
        for (std::size_t i6 = 0; i6 != n; ++i6) {
          for (std::size_t i0 = 0; i0 != n; ++i0) {
            for (std::size_t i7 = 0; i7 != n; ++i7) {
              contribution += w175[i7 + n*(i6 + n*(i5 + n*(i3 + n*(i1 + n*(i0)))))] * d2[i7 + n*(i0 + n*(i6 + n*(i1)))];
            }
          }
        }
      }
      sum += (1.0)*contribution;
    }
    {
      const std::size_t i4 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i1 = 0; i1 != n; ++i1) {
        for (std::size_t i5 = 0; i5 != n; ++i5) {
          for (std::size_t i6 = 0; i6 != n; ++i6) {
            for (std::size_t i0 = 0; i0 != n; ++i0) {
              for (std::size_t i7 = 0; i7 != n; ++i7) {
                contribution += w175[i7 + n*(i6 + n*(i5 + n*(i3 + n*(i1 + n*(i0)))))] * d3[i7 + n*(i0 + n*(i6 + n*(i5 + n*(i4 + n*(i1)))))];
              }
            }
          }
        }
      }
      sum += (1.0)*contribution;
    }
    {
      const std::size_t i5 = cell % n;
      const std::size_t i3 = cell / n;
      double contribution = 0.0;
      for (std::size_t i1 = 0; i1 != n; ++i1) {
        for (std::size_t i2 = 0; i2 != n; ++i2) {
          for (std::size_t i6 = 0; i6 != n; ++i6) {
            for (std::size_t i0 = 0; i0 != n; ++i0) {
              for (std::size_t i7 = 0; i7 != n; ++i7) {
                contribution += w175[i7 + n*(i6 + n*(i5 + n*(i2 + n*(i1 + n*(i0)))))] * d3[i7 + n*(i0 + n*(i6 + n*(i3 + n*(i2 + n*(i1)))))];
              }
            }
          }
        }
      }
      sum += (1.0)*contribution;
    }
    output[cell] = sum;
  }
}
