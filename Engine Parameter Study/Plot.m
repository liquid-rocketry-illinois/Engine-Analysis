data = readtable("ISPMap4.5kN.csv");

scatter3(data.Pc, data.OF, data.ISP, 20, data.ISP, 'filled')

xlabel('Pc')
ylabel('OF')
zlabel('ISP')

colormap("turbo")
colorbar