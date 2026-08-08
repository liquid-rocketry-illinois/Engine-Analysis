data = readtable("ISPMap5.0kN.csv");

scatter3(data.Pc, data.OF, data.ISP, 20, data.ISP, 'filled')

xlabel('Pc')
ylabel('OF')
zlabel('Tc')

colormap("turbo")
colorbar